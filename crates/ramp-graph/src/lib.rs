//! Log-structured transactional graph database.
//!
//! Every change (new node, edge, property, or deletion) is appended to a log and gets
//! the next [`LogId`]. Records are never removed: deleting or superseding one stamps its
//! `next` field with the ID of the record that ended it. That makes every past state
//! queryable — pass `before: Some(id)` to see the graph as it was before log entry `id`.
//!
//! Types, values, and property keys/values are byte strings interned once into
//! [`StrId`]s; the empty string is always [`StrId`] 0.
//!
//! ```
//! # fn main() -> ramp_graph::Result<()> {
//! let dir = tempfile::tempdir().map_err(|e| ramp_graph::GraphError::Io(e.to_string()))?;
//! let g = ramp_graph::Graph::open(dir.path().join("g.db"))?;
//! let mut txn = g.write()?;
//! let a = txn.node(b"person", b"alice")?;
//! let b = txn.node(b"person", b"bob")?;
//! txn.edge(a.id, b.id, b"knows", b"")?;
//! txn.commit()?;
//! assert_eq!(g.read()?.counts(None)?, (2, 1));
//! # Ok(())
//! # }
//! ```

pub mod lgql;
mod projection;
mod query;
pub mod value;
mod varint;

pub use projection::Projection;

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Bound;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use heed::types::Bytes;
use heed::{
    CommitOrAbort, Database, Env, EnvFlags, EnvOpenOptions, PutFlags, RoTxn, RwTxn, WithTls,
};

/// Position in the graph log. IDs start at 1; 0 means "none" (or "the graph itself"
/// when used as a property parent).
pub type LogId = u64;

/// ID of an interned byte string. 0 is the empty string.
pub type StrId = u64;

/// Everything that can go wrong.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum GraphError {
    /// The storage layer failed.
    #[error(transparent)]
    Lmdb(#[from] heed::Error),
    /// Filesystem error outside LMDB.
    #[error("io: {0}")]
    Io(String),
    /// The file holds bytes this code did not write.
    #[error("corrupt database: {0}")]
    Corrupt(&'static str),
    /// No live entry of the expected kind has this ID.
    #[error("no live {1} with id {0}")]
    NotFound(LogId, &'static str),
    /// A property value could not be encoded or decoded.
    #[error("value: {0}")]
    Value(String),
    /// A write was attempted in a read transaction.
    #[error("transaction is read-only")]
    ReadOnly,
}

/// Result alias for this crate.
pub type Result<T, E = GraphError> = std::result::Result<T, E>;

/// What a log entry records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Record {
    /// Ends `target` and, by cascade, its properties (and a node's edges).
    Deletion {
        /// The entry that was deleted.
        target: LogId,
    },
    /// A node, unique among live nodes by `(ty, val)`.
    Node {
        /// Node type.
        ty: StrId,
        /// Node value.
        val: StrId,
    },
    /// A directed edge, unique among live edges by `(src, tgt, ty, val)`.
    Edge {
        /// Edge type.
        ty: StrId,
        /// Edge value.
        val: StrId,
        /// Source node.
        src: LogId,
        /// Target node.
        tgt: LogId,
    },
    /// A property on the graph (`parent == 0`), a node, an edge, or another property.
    Prop {
        /// Owning entry.
        parent: LogId,
        /// Property key.
        key: StrId,
        /// Property value.
        val: StrId,
    },
}

impl Record {
    const fn tag(&self) -> u8 {
        match self {
            Self::Deletion { .. } => 0,
            Self::Node { .. } => 1,
            Self::Edge { .. } => 2,
            Self::Prop { .. } => 3,
        }
    }

    const fn kind(&self) -> &'static str {
        match self {
            Self::Deletion { .. } => "deletion",
            Self::Node { .. } => "node",
            Self::Edge { .. } => "edge",
            Self::Prop { .. } => "property",
        }
    }
}

/// One log entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    /// Position in the log.
    pub id: LogId,
    /// ID of the entry that deleted or superseded this one, or 0 while live.
    pub next: LogId,
    /// Payload.
    pub record: Record,
}

impl Entry {
    /// Whether this entry is visible in the view `before` (see [`Txn::counts`]).
    #[must_use]
    pub fn live_at(&self, before: Option<LogId>) -> bool {
        self.next == 0 || before.is_some_and(|b| self.next >= b)
    }

    fn encode(&self) -> Vec<u8> {
        let fields: &[u64] = match self.record {
            Record::Deletion { target } => &[target],
            Record::Node { ty, val } => &[ty, val],
            Record::Edge { ty, val, src, tgt } => &[ty, val, src, tgt],
            Record::Prop { parent, key, val } => &[parent, key, val],
        };
        let mut buf = vec![self.record.tag()];
        varint::push(&mut buf, self.next);
        for &f in fields {
            varint::push(&mut buf, f);
        }
        buf
    }

    /// # Errors
    /// Fails on storage errors or corrupt data.
    fn decode(id: LogId, bytes: &[u8]) -> Result<Self> {
        let (&tag, mut rest) = bytes
            .split_first()
            .ok_or(GraphError::Corrupt("empty log record"))?;
        let next = varint::take(&mut rest)?;
        let mut f = || varint::take(&mut rest);
        let record = match tag {
            0 => Record::Deletion { target: f()? },
            1 => Record::Node {
                ty: f()?,
                val: f()?,
            },
            2 => Record::Edge {
                ty: f()?,
                val: f()?,
                src: f()?,
                tgt: f()?,
            },
            3 => Record::Prop {
                parent: f()?,
                key: f()?,
                val: f()?,
            },
            _ => return Err(GraphError::Corrupt("unknown log record type")),
        };
        Ok(Self { id, next, record })
    }
}

/// One edge to find or create with [`Txn::edges`].
#[derive(Debug, Clone, Copy)]
pub struct EdgeSpec<'a> {
    /// Source node.
    pub src: LogId,
    /// Target node.
    pub tgt: LogId,
    /// Edge type.
    pub ty: &'a [u8],
    /// Edge value.
    pub val: &'a [u8],
}

/// Which edges of a node to visit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// Edges whose target is the node.
    In,
    /// Edges whose source is the node.
    Out,
    /// Both; a self-loop is yielded once.
    Both,
}

type Table = Database<'static, Bytes, Bytes>;

/// All tables. Keys are [`varint`] tuples unless noted; index values are empty.
#[derive(Debug, Clone, Copy)]
struct Tables {
    /// `id` → encoded [`Entry`] minus its id.
    log: Table,
    /// `StrId` (big-endian u64) → bytes.
    scalar: Table,
    /// `fnv64(bytes) ++ StrId` (both big-endian) → ''.
    scalar_idx: Table,
    /// `[ty, val, id]`.
    node_idx: Table,
    /// `[ty, val, src, tgt, id]`.
    edge_idx: Table,
    /// `[parent, key, id]`.
    prop_idx: Table,
    /// `[key, val, id]`: properties by value, for keys declared with
    /// [`Txn::index_values`] (listed in kv domain [`INDEXED`]).
    val_idx: Table,
    /// `[src, ty, edge]`.
    src_idx: Table,
    /// `[tgt, ty, edge]`.
    tgt_idx: Table,
    /// `[end]` → `[nodes, edges]`: live counts after each write txn, `end` = first ID after it.
    txnlog: Table,
    /// `[domain] ++ key` → value.
    kv: Table,
}

/// kv domain listing the property keys indexed by value: `[key]` → ''.
const INDEXED: &[u8] = b"lg.indexed";

/// Entries kept in a write txn's string cache before it is cleared (≈64 MiB at most,
/// freed with the txn).
const STR_CACHE: usize = 1 << 20;
/// Node IDs kept in a write txn's liveness cache before it is cleared.
const LIVE_CACHE: usize = 1 << 20;

/// A write txn's strings by bytes, without an allocation per string.
///
/// Bytes live in one arena, and a map keyed by their FNV hash (computed anyway for the
/// string index) points at them. A hash that collides with a different cached string is
/// not cached.
#[derive(Debug, Default)]
struct StrCache {
    by_hash: HashMap<u64, (usize, usize, StrId), BuildHasherDefault<IdHasher>>,
    arena: Vec<u8>,
}

impl StrCache {
    fn get(&self, bytes: &[u8]) -> Option<StrId> {
        let &(at, len, id) = self.by_hash.get(&fnv64(bytes))?;
        (self.arena.get(at..at + len) == Some(bytes)).then_some(id)
    }

    fn insert(&mut self, bytes: &[u8], id: StrId) {
        // ponytail: flat cap, cleared when full; an LRU if a hot set outgrows it
        if self.by_hash.len() >= STR_CACHE {
            self.clear();
        }
        let at = self.arena.len();
        if let std::collections::hash_map::Entry::Vacant(v) = self.by_hash.entry(fnv64(bytes)) {
            self.arena.extend_from_slice(bytes);
            v.insert((at, bytes.len(), id));
        }
    }

    fn clear(&mut self) {
        self.by_hash.clear();
        self.arena.clear();
    }
}

/// Fibonacci hashing for log IDs: one multiply, and sequential IDs spread evenly.
/// `SipHash` cost more than the log read it replaced on a bulk load.
#[derive(Default)]
struct IdHasher(u64);

impl Hasher for IdHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0 ^ i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

impl Tables {
    /// Opens (creating if missing) every table in `env`.
    ///
    /// # Errors
    /// Fails on storage errors.
    fn create(env: &Env) -> Result<Self> {
        let created = env.create_databases_and_commit(env.write_txn()?, |db, w| {
            let mut table = |name| db.create_database::<Bytes, Bytes>(w, Some(name));
            let tables = [
                table("log")?,
                table("scalar")?,
                table("scalar_idx")?,
                table("node_idx")?,
                table("edge_idx")?,
                table("prop_idx")?,
                table("val_idx")?,
                table("srcnode_idx")?,
                table("tgtnode_idx")?,
                table("txnlog")?,
                table("kv")?,
            ];
            Ok::<_, GraphError>(CommitOrAbort::<_, Infallible>::Commit(tables))
        })?;
        let [
            log,
            scalar,
            scalar_idx,
            node_idx,
            edge_idx,
            prop_idx,
            val_idx,
            src_idx,
            tgt_idx,
            txnlog,
            kv,
        ] = match created {
            CommitOrAbort::Commit(t) => t,
            CommitOrAbort::Abort(never) => match never {},
        };
        Ok(Self {
            log,
            scalar,
            scalar_idx,
            node_idx,
            edge_idx,
            prop_idx,
            val_idx,
            src_idx,
            tgt_idx,
            txnlog,
            kv,
        })
    }

    const fn all(&self) -> [Table; 11] {
        [
            self.log,
            self.scalar,
            self.scalar_idx,
            self.node_idx,
            self.edge_idx,
            self.prop_idx,
            self.val_idx,
            self.src_idx,
            self.tgt_idx,
            self.txnlog,
            self.kv,
        ]
    }
}

/// Address space mapped past the end of the file. The map grows before a write txn that
/// would have less, so one write txn can add at most this much data (as upstream).
const PAD: usize = if cfg!(test) { 1 << 20 } else { 1 << 30 };

/// Map size for a file of `len` bytes: whole pads, at least one pad past the end.
fn map_size(len: u64) -> usize {
    usize::try_from(len)
        .unwrap_or(usize::MAX)
        .div_ceil(PAD)
        .saturating_add(1)
        .saturating_mul(PAD)
}

/// A graph stored in one LMDB file (plus a `-lock` file beside it).
///
/// The file must only be modified through LMDB: truncating or rewriting it while it is
/// open is undefined behavior.
#[derive(Debug)]
pub struct Graph {
    env: Env,
    t: Tables,
    /// Txns active in this process, which LMDB requires to be zero to resize the map.
    txns: Mutex<Active>,
    idle: Condvar,
    /// The last [`Projection`] built; dropped by any commit, used by queries whose view
    /// is exactly the one it projects.
    projection: Mutex<Option<Arc<Projection>>>,
    /// When the last projection build finished and how long it took, for
    /// [`Txn::projection_if_due`].
    built: Mutex<Option<(Instant, Duration)>>,
    /// Resets committed in this process. A reset reuses log IDs, so a projection from
    /// before one cannot be advanced.
    epoch: AtomicU64,
    /// Itself, when opened by [`Graph::open_shared`]: lets a projection whose delta has
    /// grown be rebuilt on a background thread instead of by the query that notices.
    me: Weak<Self>,
    /// A background rebuild is running.
    rebuilding: AtomicBool,
}

/// Whether a rebuild at `now` keeps builds to at most one per `duty + 1` build-times:
/// the last build must have ended at least `duty` times its own cost ago.
fn rebuild_due(last: Option<(Instant, Duration)>, now: Instant, duty: u32) -> bool {
    last.is_none_or(|(at, cost)| now.saturating_duration_since(at) >= cost * duty)
}

/// See [`Graph::txns`] (upstream `db_t.txns` in `lib/db.c`).
#[derive(Debug, Default)]
struct Active {
    count: usize,
    /// A resize is waiting: new txns hold off so it cannot starve.
    resizing: bool,
}

/// Counts one active txn; dropping it (after the LMDB txn has ended) uncounts it.
#[derive(Debug)]
struct Ticket<'a>(&'a Graph);

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        if let Ok(mut a) = self.0.txns.lock() {
            a.count = a.count.saturating_sub(1);
            if a.count == 0 {
                self.0.idle.notify_all();
            }
        }
    }
}

const POISONED: GraphError = GraphError::Corrupt("txn counter poisoned");

impl Graph {
    /// Opens the graph at `path`, creating it if missing.
    ///
    /// # Errors
    /// Fails if the file cannot be opened or is not an LMDB file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let len = std::fs::metadata(path.as_ref()).map_or(0, |m| m.len());
        let mut opts = EnvOpenOptions::new();
        opts.map_size(map_size(len)).max_dbs(11);
        // SAFETY: NO_SUB_DIR only selects the single-file layout.
        unsafe { opts.flags(EnvFlags::NO_SUB_DIR) };
        // SAFETY: the file is only modified through LMDB, whose lock file arbitrates between
        // processes; `Graph`'s docs forbid modifying it any other way.
        let env = unsafe { opts.open(path) }?;
        let t = Tables::create(&env)?;
        Ok(Self {
            env,
            t,
            txns: Mutex::default(),
            idle: Condvar::new(),
            projection: Mutex::default(),
            built: Mutex::default(),
            epoch: AtomicU64::new(0),
            me: Weak::new(),
            rebuilding: AtomicBool::new(false),
        })
    }

    /// [`open`](Self::open), shared: when a cached projection's delta grows past a
    /// fraction of its base, queries keep advancing it while a fresh one is built on a
    /// background thread and swapped in, instead of one query paying for the build.
    ///
    /// # Errors
    /// As [`open`](Self::open).
    pub fn open_shared(path: impl AsRef<Path>) -> Result<Arc<Self>> {
        let g = Self::open(path)?;
        Ok(Arc::new_cyclic(|me| Self {
            me: Weak::clone(me),
            ..g
        }))
    }

    /// Starts a projection rebuild on a background thread unless one is running;
    /// whether one now is. Only a graph from [`open_shared`](Self::open_shared) can.
    fn rebuild_behind(&self) -> bool {
        let Some(g) = self.me.upgrade() else {
            return false;
        };
        if self.rebuilding.swap(true, Ordering::AcqRel) {
            return true;
        }
        let spawned = std::thread::Builder::new()
            .name("projection".into())
            .spawn(move || {
                // ponytail: a failed build is dropped; the next due query starts another
                let _failed = g.rebuild();
                g.rebuilding.store(false, Ordering::Release);
            });
        if spawned.is_err() {
            self.rebuilding.store(false, Ordering::Release);
        }
        spawned.is_ok()
    }

    /// Builds a projection of the current view and caches it, unless a reset made it
    /// useless meanwhile. Queries advance it over what was committed during the build.
    ///
    /// # Errors
    /// Fails on storage errors.
    fn rebuild(&self) -> Result<()> {
        // Read before the snapshot: a reset in between leaves it stale, never mislabelled.
        let epoch = self.epoch();
        let started = Instant::now();
        let t = self.read()?;
        let fresh = Arc::new(Projection::build(&t, epoch)?);
        drop(t);
        let mut slot = self
            .projection
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if self.epoch() == epoch {
            *slot = Some(fresh);
        }
        drop(slot);
        *self.built.lock().unwrap_or_else(PoisonError::into_inner) =
            Some((Instant::now(), started.elapsed()));
        Ok(())
    }

    /// Registers a txn about to start, waiting out any resize.
    ///
    /// # Errors
    /// Fails if a thread panicked while holding the counter.
    fn ticket(&self) -> Result<Ticket<'_>> {
        let mut a = self.txns.lock().map_err(|_| POISONED)?;
        while a.resizing {
            a = self.idle.wait(a).map_err(|_| POISONED)?;
        }
        a.count += 1;
        drop(a);
        Ok(Ticket(self))
    }

    /// Grows the map if less than [`PAD`] is left past the end of the file.
    ///
    /// # Errors
    /// Fails if the file cannot be stat'ed or the map cannot grow.
    fn reserve(&self) -> Result<()> {
        // `Some(new size)` when less than a pad is free past the end of the file.
        let short = |g: &Self| -> Result<Option<usize>> {
            let len = g.size()?;
            let end = usize::try_from(len)
                .unwrap_or(usize::MAX)
                .saturating_add(PAD);
            Ok((g.env.info().map_size < end).then(|| map_size(len)))
        };
        if short(self)?.is_none() {
            return Ok(());
        }
        let mut a = self.txns.lock().map_err(|_| POISONED)?;
        while a.resizing {
            a = self.idle.wait(a).map_err(|_| POISONED)?; // another thread is on it
        }
        a.resizing = true;
        while a.count > 0 {
            a = self.idle.wait(a).map_err(|_| POISONED)?;
        }
        let grown = short(self).and_then(|want| match want {
            // SAFETY: `count` is zero and `resizing` keeps new txns from starting, and every
            // txn holds a `Ticket` for its whole life: no txn of this env is active in the process.
            Some(want) => unsafe { self.env.resize(want) }.map_err(GraphError::from),
            None => Ok(()),
        });
        a.resizing = false;
        self.idle.notify_all();
        drop(a);
        grown
    }

    /// Forgets the cached projection; a query that wants one builds it again.
    pub fn drop_projection(&self) {
        *self
            .projection
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
    }

    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// The cached projection, whatever view it projects.
    #[must_use]
    pub fn cached_projection(&self) -> Option<Arc<Projection>> {
        self.projection
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Starts a read transaction: a consistent snapshot that never blocks writers.
    ///
    /// # Errors
    /// Fails if LMDB is out of reader slots.
    pub fn read(&self) -> Result<Txn<'_>> {
        let ticket = self.ticket()?;
        let mut txn = Txn {
            g: self,
            inner: Inner::Ro(self.env.read_txn()?),
            state: State::default(),
            parent: None,
            strs: StrCache::default(),
            old_live: HashSet::default(),
            new_live: Vec::new(),
            indexed: None,
            _ticket: Some(ticket),
        };
        // The snapshot is fixed, so the end of the log is too: look it up once, not
        // on every view normalisation.
        txn.state.next_log = txn.next_id()?;
        Ok(txn)
    }

    /// Starts a write transaction. Blocks while another write transaction is open, and,
    /// when the map must grow first, until this process has no other txn on the graph
    /// (so do not call it while this thread holds one).
    ///
    /// # Errors
    /// Fails if LMDB cannot start the transaction or grow the map.
    pub fn write(&self) -> Result<Txn<'_>> {
        self.reserve()?;
        let ticket = self.ticket()?;
        let mut txn = Txn {
            g: self,
            inner: Inner::Rw(self.env.write_txn()?),
            state: State::default(),
            parent: None,
            strs: StrCache::default(),
            old_live: HashSet::default(),
            new_live: Vec::new(),
            indexed: None,
            _ticket: Some(ticket),
        };
        txn.state.begin = txn.next_id()?;
        txn.state.next_log = txn.state.begin;
        Ok(txn)
    }

    /// Flushes committed data to disk.
    ///
    /// # Errors
    /// Fails if the sync fails.
    pub fn sync(&self) -> Result<()> {
        Ok(self.env.force_sync()?)
    }

    /// Size of the database file in bytes.
    ///
    /// # Errors
    /// Fails if the file cannot be stat'ed.
    pub fn size(&self) -> Result<u64> {
        Ok(self.env.real_disk_size()?)
    }

    /// Writes a consistent, packed copy of the graph to a new file at `path`.
    ///
    /// Every table is rewritten in key order with `MDB_APPEND`, so each page is full:
    /// the live file's out-of-order index inserts leave pages about half full, and a
    /// plain compacting copy keeps them that way.
    ///
    /// # Errors
    /// Fails if `path` exists or cannot be written; a partial file is removed.
    pub fn snapshot(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if path.exists() {
            return Err(GraphError::Io(format!("{} exists", path.display())));
        }
        let packed = self.pack_into(path);
        if packed.is_err() {
            std::fs::remove_file(path).unwrap_or_default(); // best effort
        }
        packed
    }

    /// # Errors
    /// Fails on storage errors.
    fn pack_into(&self, path: &Path) -> Result<()> {
        let src = self.read()?;
        let mut opts = EnvOpenOptions::new();
        opts.map_size(map_size(self.size()?)).max_dbs(11);
        // SAFETY: NO_SUB_DIR selects the single-file layout; NO_LOCK skips the lock file,
        // which is sound because this env is private to this call until it is dropped.
        unsafe { opts.flags(EnvFlags::NO_SUB_DIR | EnvFlags::NO_LOCK) };
        // SAFETY: the file is new and only this function opens it.
        let env = unsafe { opts.open(path) }?;
        let dst = Tables::create(&env)?;
        for (from, to) in self.t.all().into_iter().zip(dst.all()) {
            let mut w = env.write_txn()?;
            for (n, kv) in from.iter(src.ro())?.enumerate() {
                let (k, v) = kv?;
                to.put_with_flags(&mut w, PutFlags::APPEND, k, v)?;
                // Bounded txns, so a large graph never builds one huge dirty list.
                if n % (1 << 16) == (1 << 16) - 1 {
                    w.commit()?;
                    w = env.write_txn()?;
                }
            }
            w.commit()?;
        }
        Ok(())
    }
}

/// Per-write-txn bookkeeping, copied into the parent when a nested txn commits.
#[derive(Debug, Clone, Copy, Default)]
struct State {
    /// First log ID of the top-level txn.
    begin: LogId,
    node_delta: i64,
    edge_delta: i64,
    /// Next log ID (write txns only; 0 = not yet known).
    next_log: LogId,
    /// Next string ID (0 = not yet known).
    next_str: StrId,
    /// The txn reset the graph.
    reset: bool,
}

enum Inner<'a> {
    Ro(RoTxn<'a, WithTls>),
    Rw(RwTxn<'a>),
}

/// A read or write transaction. Read methods take `&self`, writes `&mut self`.
///
/// Dropping a transaction without [`commit`](Self::commit) aborts it.
pub struct Txn<'a> {
    g: &'a Graph,
    inner: Inner<'a>,
    state: State,
    parent: Option<&'a mut State>,
    /// Strings this write txn has already found in the string table, by bytes.
    strs: StrCache,
    /// Nodes this write txn has already seen live; `end` removes what it ends. Nodes
    /// it created itself (`id >= state.begin`) are bits of `new_live`, the rest are in
    /// `old_live`. In a read txn `begin` is 0 and only `old_live` is used.
    old_live: HashSet<LogId, BuildHasherDefault<IdHasher>>,
    new_live: Vec<u64>,
    /// Keys indexed by value, loaded on this txn's first property write.
    indexed: Option<Vec<StrId>>,
    /// Held until the LMDB txn has ended (fields drop in order); nested txns ride on
    /// their parent's.
    _ticket: Option<Ticket<'a>>,
}

impl std::fmt::Debug for Txn<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Txn")
            .field("write", &matches!(self.inner, Inner::Rw(_)))
            .field("nested", &self.parent.is_some())
            .finish_non_exhaustive()
    }
}

/// An iterator of live entries.
pub trait Entries: Iterator<Item = Result<Entry>> {}
impl<I: Iterator<Item = Result<Entry>>> Entries for I {}

impl<'a> Txn<'a> {
    fn ro(&self) -> &RoTxn<'a> {
        match &self.inner {
            Inner::Ro(t) => t,
            Inner::Rw(t) => t,
        }
    }

    /// # Errors
    /// [`GraphError::ReadOnly`] in a read txn.
    const fn rw(&mut self) -> Result<&mut RwTxn<'a>> {
        match &mut self.inner {
            Inner::Ro(_) => Err(GraphError::ReadOnly),
            Inner::Rw(t) => Ok(t),
        }
    }

    // ── Reads ──

    /// The ID the next log entry will get.
    ///
    /// # Errors
    /// Fails on storage errors.
    pub fn next_id(&self) -> Result<LogId> {
        if self.state.next_log != 0 {
            return Ok(self.state.next_log);
        }
        match self.g.t.log.last(self.ro())? {
            Some((k, _)) => varint::last(k)?
                .checked_add(1)
                .ok_or(GraphError::Corrupt("log id overflow")),
            None => Ok(1),
        }
    }

    /// A read-optimised [`Projection`] of this txn's view. A cached one for an earlier
    /// view is advanced over the log entries since (cheap: proportional to them); one
    /// is built from scratch when there is none, a reset intervened, or its delta has
    /// grown past a fraction of its base (in the background, for a graph from
    /// [`Graph::open_shared`], while this one is advanced as usual). [`query`](Self::query) calls on this view use
    /// it. Only read txns update the cache: a write txn's view includes writes that may
    /// never commit.
    ///
    /// # Errors
    /// Fails on storage errors.
    pub fn projection(&self) -> Result<Arc<Projection>> {
        self.projection_for(None)?
            .ok_or(GraphError::Corrupt("projection not built"))
    }

    /// [`projection`](Self::projection), except that a full build happens only when it
    /// keeps builds to at most one part in `duty + 1` of this graph's time; otherwise
    /// `None`, and the caller reads LMDB. Advancing a cached projection is always done.
    ///
    /// # Errors
    /// Fails on storage errors.
    pub fn projection_if_due(&self, duty: u32) -> Result<Option<Arc<Projection>>> {
        self.projection_for(Some(duty))
    }

    /// # Errors
    /// Fails on storage errors.
    fn projection_for(&self, duty: Option<u32>) -> Result<Option<Arc<Projection>>> {
        let end = self.next_id()?;
        let epoch = self.g.epoch();
        let cacheable = matches!(self.inner, Inner::Ro(_));
        let last = *self.g.built.lock().unwrap_or_else(PoisonError::into_inner);
        let due = duty.is_none_or(|d| rebuild_due(last, Instant::now(), d));
        {
            let mut slot = self
                .g
                .projection
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(p) = slot
                .as_mut()
                .filter(|p| p.epoch() == epoch && p.end() <= end)
                .filter(|p| !(due && p.wants_rebuild()) || self.g.rebuild_behind())
            {
                if p.end() == end {
                    return Ok(Some(Arc::clone(p)));
                }
                if cacheable {
                    // Advanced in place unless a query still holds it (then copied).
                    Arc::make_mut(p).advance(self)?;
                    return Ok(Some(Arc::clone(p)));
                }
                let mut mine = Projection::clone(p);
                drop(slot);
                mine.advance(self)?;
                return Ok(Some(Arc::new(mine)));
            }
        }
        if !due {
            return Ok(None);
        }
        let started = Instant::now();
        let s = Arc::new(Projection::build(self, epoch)?);
        if cacheable {
            *self
                .g
                .projection
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(Arc::clone(&s));
            *self.g.built.lock().unwrap_or_else(PoisonError::into_inner) =
                Some((Instant::now(), started.elapsed()));
        }
        Ok(Some(s))
    }

    /// Normalizes a view bound: `None`, or one that covers the whole log, means "now".
    ///
    /// # Errors
    /// Fails on storage errors or corrupt data.
    fn view(&self, before: Option<LogId>) -> Result<Option<LogId>> {
        Ok(match before {
            Some(b) if b < self.next_id()? => Some(b),
            _ => None,
        })
    }

    /// Fetches any log entry by ID, live or not.
    ///
    /// # Errors
    /// Fails on storage errors or a corrupt record.
    pub fn entry(&self, id: LogId) -> Result<Option<Entry>> {
        self.g
            .t
            .log
            .get(self.ro(), &varint::pack(&[id]))?
            .map(|b| Entry::decode(id, b))
            .transpose()
    }

    /// Fetches a live entry and checks its kind (`"node"`, `"entry"` for any non-deletion).
    ///
    /// # Errors
    /// Fails on storage errors or corrupt data.
    fn live(&self, id: LogId, kind: &'static str) -> Result<Entry> {
        self.entry(id)?
            .filter(|e| {
                e.next == 0
                    && match kind {
                        "entry" => !matches!(e.record, Record::Deletion { .. }),
                        k => e.record.kind() == k,
                    }
            })
            .ok_or(GraphError::NotFound(id, kind))
    }

    /// Bytes of an interned string.
    ///
    /// # Errors
    /// Fails if `id` was never interned.
    pub fn string(&self, id: StrId) -> Result<&[u8]> {
        if id == 0 {
            return Ok(b"");
        }
        self.g
            .t
            .scalar
            .get(self.ro(), &id.to_be_bytes())?
            .ok_or(GraphError::Corrupt("dangling string id"))
    }

    /// The ID of an already-interned string.
    ///
    /// # Errors
    /// Fails on storage errors.
    pub fn string_id(&self, bytes: &[u8]) -> Result<Option<StrId>> {
        if bytes.is_empty() {
            return Ok(Some(0));
        }
        for kv in self
            .g
            .t
            .scalar_idx
            .prefix_iter(self.ro(), &fnv64(bytes).to_be_bytes())?
        {
            let (k, _) = kv?;
            let id = k
                .get(8..)
                .and_then(|s| <[u8; 8]>::try_from(s).ok())
                .map(u64::from_be_bytes)
                .ok_or(GraphError::Corrupt("bad string index key"))?;
            if self.string(id)? == bytes {
                return Ok(Some(id));
            }
        }
        Ok(None)
    }

    /// Latest entry in `table` under `prefix` visible in view `before`.
    ///
    /// # Errors
    /// Fails on storage errors or corrupt data.
    fn lookup(&self, table: Table, prefix: &[u8], before: Option<LogId>) -> Result<Option<Entry>> {
        let before = self.view(before)?;
        let mut upper = prefix.to_vec();
        match before {
            Some(b) => varint::push(&mut upper, b),
            None => upper.push(0xff), // sorts after every length byte
        }
        let Some((k, _)) = table.get_lower_than(self.ro(), &upper)? else {
            return Ok(None);
        };
        if !k.starts_with(prefix) {
            return Ok(None);
        }
        let id = varint::last(k)?;
        let e = self
            .entry(id)?
            .ok_or(GraphError::Corrupt("index points past log"))?;
        Ok(e.live_at(before).then_some(e))
    }

    /// Live entries indexed in `table` under `prefix` in view `before`.
    ///
    /// # Errors
    /// Fails on storage errors or corrupt data.
    fn scan(
        &self,
        table: Table,
        prefix: Vec<u8>,
        before: Option<LogId>,
    ) -> Result<impl Entries + '_> {
        let before = self.view(before)?;
        // LMDB rejects empty seek keys, so an empty prefix scans from the start.
        let lo = if prefix.is_empty() {
            Bound::Unbounded
        } else {
            Bound::Included(prefix.as_slice())
        };
        let iter = table.range(self.ro(), &(lo, Bound::Unbounded))?;
        Ok(iter
            .take_while(move |kv| {
                kv.as_ref().is_ok_and(|(k, _)| k.starts_with(&prefix)) || kv.is_err()
            })
            .filter_map(move |kv| {
                let found: Result<Option<Entry>> = (|| {
                    let id = varint::last(kv?.0)?;
                    if before.is_some_and(|b| id >= b) {
                        return Ok(None);
                    }
                    let e = self
                        .entry(id)?
                        .ok_or(GraphError::Corrupt("index points past log"))?;
                    Ok(e.live_at(before).then_some(e))
                })();
                found.transpose()
            }))
    }

    /// The node `(ty, val)` in view `before`.
    ///
    /// # Errors
    /// Fails on storage errors.
    pub fn node_lookup(
        &self,
        ty: &[u8],
        val: &[u8],
        before: Option<LogId>,
    ) -> Result<Option<Entry>> {
        let (Some(ty), Some(val)) = (self.string_id(ty)?, self.string_id(val)?) else {
            return Ok(None);
        };
        self.lookup(self.g.t.node_idx, &varint::pack(&[ty, val]), before)
    }

    /// The edge `src -[ty, val]-> tgt` in view `before`.
    ///
    /// # Errors
    /// Fails on storage errors.
    pub fn edge_lookup(
        &self,
        src: LogId,
        tgt: LogId,
        ty: &[u8],
        val: &[u8],
        before: Option<LogId>,
    ) -> Result<Option<Entry>> {
        let (Some(ty), Some(val)) = (self.string_id(ty)?, self.string_id(val)?) else {
            return Ok(None);
        };
        self.lookup(
            self.g.t.edge_idx,
            &varint::pack(&[ty, val, src, tgt]),
            before,
        )
    }

    /// Property `key` of `parent` (0 = the graph) in view `before`.
    ///
    /// # Errors
    /// Fails on storage errors.
    pub fn prop(&self, parent: LogId, key: &[u8], before: Option<LogId>) -> Result<Option<Entry>> {
        let Some(key) = self.string_id(key)? else {
            return Ok(None);
        };
        self.lookup(self.g.t.prop_idx, &varint::pack(&[parent, key]), before)
    }

    /// Properties of `parent` (0 = the graph), ordered by key ID.
    ///
    /// # Errors
    /// Fails on storage errors.
    pub fn props(&self, parent: LogId, before: Option<LogId>) -> Result<impl Entries + '_> {
        self.scan(self.g.t.prop_idx, varint::pack(&[parent]), before)
    }

    /// Live properties `key = val` (interned IDs) in view `before`, by key, value, then ID.
    ///
    /// # Errors
    /// Fails on storage errors.
    pub(crate) fn props_valued(
        &self,
        key: StrId,
        val: StrId,
        before: Option<LogId>,
    ) -> Result<impl Entries + '_> {
        self.scan(self.g.t.val_idx, varint::pack(&[key, val]), before)
    }

    /// All nodes, or those of type `ty`.
    ///
    /// # Errors
    /// Fails on storage errors.
    pub fn nodes(&self, ty: Option<&[u8]>, before: Option<LogId>) -> Result<impl Entries + '_> {
        self.by_type(self.g.t.node_idx, ty, before)
    }

    /// All edges, or those of type `ty`.
    ///
    /// # Errors
    /// Fails on storage errors.
    pub fn edges(&self, ty: Option<&[u8]>, before: Option<LogId>) -> Result<impl Entries + '_> {
        self.by_type(self.g.t.edge_idx, ty, before)
    }

    /// # Errors
    /// Fails on storage errors or corrupt data.
    fn by_type(
        &self,
        table: Table,
        ty: Option<&[u8]>,
        before: Option<LogId>,
    ) -> Result<impl Entries + '_> {
        let prefix = match ty {
            None => Some(Vec::new()),
            Some(ty) => self.string_id(ty)?.map(|t| varint::pack(&[t])),
        };
        Ok(prefix
            .map(|p| self.scan(table, p, before))
            .transpose()?
            .into_iter()
            .flatten())
    }

    /// Edges of `node` in direction `dir`, optionally only of type `ty`.
    ///
    /// # Errors
    /// Fails on storage errors.
    pub fn node_edges(
        &self,
        node: LogId,
        dir: Direction,
        ty: Option<&[u8]>,
        before: Option<LogId>,
    ) -> Result<impl Entries + '_> {
        let mut prefix = varint::pack(&[node]);
        if let Some(ty) = ty {
            match self.string_id(ty)? {
                Some(t) => varint::push(&mut prefix, t),
                None => prefix.clear(), // unknown type: scan nothing
            }
        }
        let side = |table, wanted| {
            (wanted && !prefix.is_empty())
                .then(|| self.scan(table, prefix.clone(), before))
                .transpose()
        };
        let ins = side(self.g.t.tgt_idx, dir != Direction::Out)?;
        let outs = side(self.g.t.src_idx, dir != Direction::In)?;
        let both = dir == Direction::Both;
        let is_loop = |e: &Result<Entry>| matches!(e, Ok(Entry { record: Record::Edge { src, tgt, .. }, .. }) if src == tgt);
        Ok(ins.into_iter().flatten().chain(
            outs.into_iter()
                .flatten()
                .filter(move |e| !(both && is_loop(e))),
        ))
    }

    /// Live `(nodes, edges)` in view `before`.
    ///
    /// Starts from the counts saved at the last write-txn boundary at or before the view
    /// and replays the log from there.
    ///
    /// # Errors
    /// Fails on storage errors or a corrupt log.
    pub fn counts(&self, before: Option<LogId>) -> Result<(u64, u64)> {
        let end = match self.view(before)? {
            Some(b) => b,
            None => self.next_id()?,
        };
        let (mut pos, mut nodes, mut edges) = match self
            .g
            .t
            .txnlog
            .get_lower_than_or_equal_to(self.ro(), &varint::pack(&[end]))?
        {
            Some((k, mut v)) => (
                varint::last(k)?,
                varint::take(&mut v)?,
                varint::take(&mut v)?,
            ),
            None => (1, 0, 0),
        };
        // ponytail: replays the uncommitted part of a write txn on every call; track live deltas if hot.
        let (lo, hi) = (varint::pack(&[pos]), varint::pack(&[end]));
        for kv in self.g.t.log.range(
            self.ro(),
            &(
                Bound::Included(lo.as_slice()),
                Bound::Excluded(hi.as_slice()),
            ),
        )? {
            let (k, v) = kv?;
            pos = varint::last(k)?;
            match Entry::decode(pos, v)?.record {
                Record::Node { .. } => nodes += 1,
                Record::Edge { .. } => edges += 1,
                Record::Prop { .. } => {}
                Record::Deletion { target } => match self.entry(target)?.map(|e| e.record) {
                    Some(Record::Node { .. }) => {
                        nodes = nodes
                            .checked_sub(1)
                            .ok_or(GraphError::Corrupt("count underflow"))?;
                        let cascaded = self.edges_ended_by(target, pos)?;
                        edges = edges
                            .checked_sub(cascaded)
                            .ok_or(GraphError::Corrupt("count underflow"))?;
                    }
                    Some(Record::Edge { .. }) => {
                        edges = edges
                            .checked_sub(1)
                            .ok_or(GraphError::Corrupt("count underflow"))?;
                    }
                    Some(Record::Prop { .. } | Record::Deletion { .. }) => {}
                    None => return Err(GraphError::Corrupt("deletion of missing entry")),
                },
            }
        }
        Ok((nodes, edges))
    }

    /// Number of `node`'s edges that deletion `del` ended (self-loops counted once).
    ///
    /// # Errors
    /// Fails on storage errors or corrupt data.
    fn edges_ended_by(&self, node: LogId, del: LogId) -> Result<u64> {
        let mut n = 0;
        for (table, skip_loops) in [(self.g.t.src_idx, false), (self.g.t.tgt_idx, true)] {
            for kv in table.prefix_iter(self.ro(), &varint::pack(&[node]))? {
                let id = varint::last(kv?.0)?;
                if let Some(Entry {
                    next,
                    record: Record::Edge { src, tgt, .. },
                    ..
                }) = self.entry(id)?
                    && next == del
                    && !(skip_loops && src == tgt)
                {
                    n += 1;
                }
            }
        }
        Ok(n)
    }

    /// Value stored under `key` in `domain`.
    ///
    /// # Errors
    /// Fails on storage errors.
    pub fn kv_get(&self, domain: &[u8], key: &[u8]) -> Result<Option<&[u8]>> {
        let Some(d) = self.string_id(domain)? else {
            return Ok(None);
        };
        let mut k = varint::pack(&[d]);
        k.extend_from_slice(key);
        Ok(self.g.t.kv.get(self.ro(), &k)?)
    }

    /// `(key, value)` pairs in `domain` whose key starts with `prefix`, in key order.
    ///
    /// # Errors
    /// Fails on storage errors.
    pub fn kv_iter(
        &self,
        domain: &[u8],
        prefix: &[u8],
    ) -> Result<impl Iterator<Item = Result<(&[u8], &[u8])>> + '_> {
        let it = self.string_id(domain)?.map(|d| -> Result<_> {
            let mut k = varint::pack(&[d]);
            let skip = k.len();
            k.extend_from_slice(prefix);
            Ok(self.g.t.kv.prefix_iter(self.ro(), &k)?.map(move |kv| {
                let (k, v) = kv?;
                Ok((k.get(skip..).unwrap_or_default(), v))
            }))
        });
        Ok(it.transpose()?.into_iter().flatten())
    }

    /// All log entries in `start..end` (`None` = to the end), live or not, in order.
    ///
    /// # Errors
    /// Fails on storage errors or a corrupt record.
    pub fn log(&self, start: LogId, end: Option<LogId>) -> Result<impl Entries + '_> {
        let (lo, hi) = (varint::pack(&[start]), end.map(|e| varint::pack(&[e])));
        let hi = hi.as_deref().map_or(Bound::Unbounded, Bound::Excluded);
        Ok(self
            .g
            .t
            .log
            .range(self.ro(), &(Bound::Included(lo.as_slice()), hi))?
            .map(|kv| {
                let (k, v) = kv?;
                Entry::decode(varint::last(k)?, v)
            }))
    }

    /// Highest log ID that changed entry `id` (or the graph, for 0) in view `before`:
    /// its creation or end, or the creation or end of any of its direct properties.
    ///
    /// # Errors
    /// Fails on storage errors or a corrupt record.
    pub fn update_id(&self, id: LogId, before: Option<LogId>) -> Result<LogId> {
        let view = self.view(before)?;
        let latest = |e: &Entry| {
            if e.next != 0 && view.is_none_or(|b| e.next < b) {
                e.next
            } else {
                e.id
            }
        };
        let mut max = match self.entry(id)? {
            Some(e) if id != 0 && view.is_none_or(|b| id < b) => latest(&e),
            _ => 0,
        };
        for kv in self
            .g
            .t
            .prop_idx
            .prefix_iter(self.ro(), &varint::pack(&[id]))?
        {
            let pid = varint::last(kv?.0)?;
            if view.is_none_or(|b| pid < b) {
                let p = self
                    .entry(pid)?
                    .ok_or(GraphError::Corrupt("index points past log"))?;
                max = max.max(latest(&p));
            }
        }
        Ok(max)
    }

    /// Number of items queued in `domain` (see [`fifo_push`](Self::fifo_push)).
    ///
    /// # Errors
    /// Fails on storage errors.
    pub fn fifo_len(&self, domain: &[u8]) -> Result<u64> {
        self.kv_iter(domain, b"")?
            .try_fold(0, |n, kv| kv.map(|_| n + 1))
    }

    // ── Writes ──

    /// # Errors
    /// Fails on storage errors or corrupt data.
    fn next_string_id(&self) -> Result<StrId> {
        if self.state.next_str != 0 {
            return Ok(self.state.next_str);
        }
        match self.g.t.scalar.last(self.ro())? {
            Some((k, _)) => <[u8; 8]>::try_from(k)
                .map(u64::from_be_bytes)
                .map_err(|_| GraphError::Corrupt("bad string id"))?
                .checked_add(1)
                .ok_or(GraphError::Corrupt("string id overflow")),
            None => Ok(1),
        }
    }

    /// [`string_id`](Self::string_id) through a per-txn cache of strings already on
    /// disk: a repeated type or value costs one hash instead of two LMDB reads.
    /// Only hits are cached, so a stream of unique values never fills it.
    ///
    /// # Errors
    /// Fails on storage errors or corrupt data.
    fn known(&mut self, bytes: &[u8]) -> Result<Option<StrId>> {
        if let Some(id) = self.strs.get(bytes) {
            return Ok(Some(id));
        }
        let id = self.string_id(bytes)?;
        if let Some(id) = id {
            self.remember(bytes, id);
        }
        Ok(id)
    }

    /// Adds a string this txn has seen, on disk or just interned, to its cache.
    fn remember(&mut self, bytes: &[u8], id: StrId) {
        self.strs.insert(bytes, id);
    }

    /// Interns `bytes`, returning its ID.
    ///
    /// # Errors
    /// Fails on storage errors or corrupt data.
    fn intern(&mut self, bytes: &[u8]) -> Result<StrId> {
        let known = self.known(bytes)?;
        self.intern_known(bytes, known)
    }

    /// Interns `bytes` whose lookup already returned `known`.
    ///
    /// # Errors
    /// Fails on storage errors or corrupt data.
    fn intern_known(&mut self, bytes: &[u8], known: Option<StrId>) -> Result<StrId> {
        if let Some(id) = known {
            return Ok(id);
        }
        let id = self.next_string_id()?;
        self.state.next_str = id
            .checked_add(1)
            .ok_or(GraphError::Corrupt("string id overflow"))?;
        let t = self.g.t;
        let w = self.rw()?;
        t.scalar
            .put_with_flags(w, PutFlags::APPEND, &id.to_be_bytes(), bytes)?;
        let mut k = fnv64(bytes).to_be_bytes().to_vec();
        k.extend_from_slice(&id.to_be_bytes());
        t.scalar_idx.put(w, &k, &[])?;
        self.remember(bytes, id);
        Ok(id)
    }

    /// # Errors
    /// Fails on storage errors or corrupt data.
    fn put_idx(&mut self, table: Table, key: &[u64]) -> Result<()> {
        Ok(table.put(self.rw()?, &varint::pack(key), &[])?)
    }

    /// Writes index keys given in ascending order. Keys past the table's last key go in
    /// with `MDB_APPEND`, which skips the B-tree search and fills pages completely; the
    /// rest are ordinary inserts.
    ///
    /// # Errors
    /// Fails on storage errors.
    fn put_sorted<'k>(
        &mut self,
        table: Table,
        keys: impl Iterator<Item = &'k [u64]>,
    ) -> Result<()> {
        let mut last = table.last(self.ro())?.map(|(k, _)| k.to_vec());
        let w = self.rw()?;
        for k in keys {
            let packed = varint::pack(k);
            if last
                .as_ref()
                .is_none_or(|l| packed.as_slice() > l.as_slice())
            {
                table.put_with_flags(w, PutFlags::APPEND, &packed, &[])?;
                last = None; // every later key is larger still
            } else {
                table.put(w, &packed, &[])?;
            }
        }
        Ok(())
    }

    /// Appends `record`, first ending `supersedes` (and its dependents) if non-zero.
    ///
    /// # Errors
    /// Fails on storage errors or corrupt data.
    fn append(&mut self, record: Record, supersedes: LogId) -> Result<Entry> {
        let e = Entry {
            id: self.next_id()?,
            next: 0,
            record,
        };
        self.rw()?;
        self.state.next_log =
            e.id.checked_add(1)
                .ok_or(GraphError::Corrupt("log id overflow"))?;
        if supersedes != 0 {
            self.end(supersedes, e.id)?;
        }
        let t = self.g.t;
        t.log.put_with_flags(
            self.rw()?,
            PutFlags::APPEND,
            &varint::pack(&[e.id]),
            &e.encode(),
        )?;
        Ok(e)
    }

    /// Marks `root` and everything hanging off it as ended by log entry `by`.
    ///
    /// # Errors
    /// Fails on storage errors or corrupt data.
    fn end(&mut self, root: LogId, by: LogId) -> Result<()> {
        let t = self.g.t;
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            // Already-ended children are skipped: a self-loop is reachable twice.
            let Some(mut e) = self.entry(id)?.filter(|e| e.next == 0) else {
                continue;
            };
            e.next = by;
            t.log.put(self.rw()?, &varint::pack(&[id]), &e.encode())?;
            self.forget_live(id);
            let key = varint::pack(&[id]);
            let mut children: Vec<LogId> = self
                .scan(t.prop_idx, key.clone(), None)?
                .map(|c| c.map(|c| c.id))
                .collect::<Result<_>>()?;
            match e.record {
                Record::Node { .. } => {
                    self.state.node_delta -= 1;
                    for table in [t.src_idx, t.tgt_idx] {
                        for c in self.scan(table, key.clone(), None)? {
                            children.push(c?.id);
                        }
                    }
                }
                Record::Edge { .. } => self.state.edge_delta -= 1,
                Record::Prop { .. } | Record::Deletion { .. } => {}
            }
            stack.extend(children);
        }
        Ok(())
    }

    /// Bit position of `id` in `new_live`, if it was logged by this txn.
    fn new_bit(&self, id: LogId) -> Option<(usize, u64)> {
        let off = id
            .checked_sub(self.state.begin)
            .filter(|_| self.state.begin > 0)?;
        Some((usize::try_from(off / 64).ok()?, 1 << (off % 64)))
    }

    /// Remembers that `node` is live in this txn (see [`live_node`](Self::live_node)).
    fn saw_live(&mut self, node: LogId) {
        if let Some((word, bit)) = self.new_bit(node) {
            if self.new_live.len() <= word {
                self.new_live.resize(word + 1, 0);
            }
            if let Some(w) = self.new_live.get_mut(word) {
                *w |= bit;
            }
        } else {
            // ponytail: flat cap, cleared when full; an LRU if a hot set outgrows it
            if self.old_live.len() >= LIVE_CACHE {
                self.old_live.clear();
            }
            self.old_live.insert(node);
        }
    }

    fn forget_live(&mut self, node: LogId) {
        match self.new_bit(node) {
            Some((word, bit)) => {
                if let Some(w) = self.new_live.get_mut(word) {
                    *w &= !bit;
                }
            }
            None => {
                self.old_live.remove(&node);
            }
        }
    }

    fn seen_live(&self, node: LogId) -> bool {
        match self.new_bit(node) {
            Some((word, bit)) => self.new_live.get(word).is_some_and(|w| w & bit != 0),
            None => self.old_live.contains(&node),
        }
    }

    /// [`live`](Self::live) for a node, through the per-txn cache: an endpoint this txn
    /// created, found, or already checked costs a bit test or a hash probe instead of
    /// a log read.
    ///
    /// # Errors
    /// [`GraphError::NotFound`] if `id` is not a live node.
    fn live_node(&mut self, id: LogId) -> Result<()> {
        if !self.seen_live(id) {
            self.live(id, "node")?;
            self.saw_live(id);
        }
        Ok(())
    }

    /// Finds or creates node `(ty, val)`. Works in a read txn if the node exists.
    ///
    /// # Errors
    /// [`GraphError::ReadOnly`] if it would have to be created in a read txn.
    pub fn node(&mut self, ty: &[u8], val: &[u8]) -> Result<Entry> {
        let (t0, v0) = (self.known(ty)?, self.known(val)?);
        if let (Some(t), Some(v)) = (t0, v0)
            && let Some(e) = self.lookup(self.g.t.node_idx, &varint::pack(&[t, v]), None)?
        {
            self.saw_live(e.id);
            return Ok(e);
        }
        let (ty, val) = (self.intern_known(ty, t0)?, self.intern_known(val, v0)?);
        let e = self.append(Record::Node { ty, val }, 0)?;
        self.put_idx(self.g.t.node_idx, &[ty, val, e.id])?;
        self.state.node_delta += 1;
        self.saw_live(e.id);
        Ok(e)
    }

    /// Finds or creates edge `src -[ty, val]-> tgt` between live nodes.
    ///
    /// # Errors
    /// [`GraphError::NotFound`] if `src` or `tgt` is not a live node;
    /// [`GraphError::ReadOnly`] if it would have to be created in a read txn.
    pub fn edge(&mut self, src: LogId, tgt: LogId, ty: &[u8], val: &[u8]) -> Result<Entry> {
        self.live_node(src)?;
        self.live_node(tgt)?;
        let (t0, v0) = (self.known(ty)?, self.known(val)?);
        if let (Some(t), Some(v)) = (t0, v0)
            && let Some(e) =
                self.lookup(self.g.t.edge_idx, &varint::pack(&[t, v, src, tgt]), None)?
        {
            return Ok(e);
        }
        let (ty, val) = (self.intern_known(ty, t0)?, self.intern_known(val, v0)?);
        let e = self.append(Record::Edge { ty, val, src, tgt }, 0)?;
        let t = self.g.t;
        self.put_idx(t.edge_idx, &[ty, val, src, tgt, e.id])?;
        self.put_idx(t.src_idx, &[src, ty, e.id])?;
        self.put_idx(t.tgt_idx, &[tgt, ty, e.id])?;
        self.state.edge_delta += 1;
        Ok(e)
    }

    /// [`edge`](Self::edge) for a batch: the same entries, in `specs` order, but the
    /// three index tables are each written in their own key order after all the log
    /// records, so a large batch costs sequential B-tree inserts instead of random ones.
    /// A spec repeated within the batch yields the same entry.
    ///
    /// # Errors
    /// As [`edge`](Self::edge); nothing is written if any spec fails.
    pub fn edge_batch(&mut self, specs: &[EdgeSpec<'_>]) -> Result<Vec<Entry>> {
        let bad = || GraphError::Corrupt("edge batch index");
        // Interned strings and liveness first, so a bad spec fails before any write.
        let mut keys: Vec<(StrId, StrId, LogId, LogId)> = Vec::with_capacity(specs.len());
        for s in specs {
            self.live_node(s.src)?;
            self.live_node(s.tgt)?;
            let (ty, val) = (self.intern(s.ty)?, self.intern(s.val)?);
            keys.push((ty, val, s.src, s.tgt));
        }
        // Existing edges, looked up in key order so the seeks share pages. Duplicates
        // within the batch sort together and resolve to their first occurrence.
        let mut order: Vec<usize> = (0..specs.len()).collect();
        order.sort_by_key(|&i| keys.get(i).copied());
        let mut out: Vec<Option<Entry>> = vec![None; specs.len()];
        let mut fresh: Vec<usize> = Vec::new();
        // A batch whose smallest key sorts after everything in the edge index cannot
        // name an existing edge: skip the lookups (a bulk load into a new graph).
        let all_new = match (
            order.first().and_then(|&i| keys.get(i)),
            self.g.t.edge_idx.last(self.ro())?,
        ) {
            (_, None) => true,
            (Some(&k), Some((last, _))) => varint::pack(&<[u64; 4]>::from(k)).as_slice() > last,
            (None, Some(_)) => false,
        };
        let mut run_start = 0;
        while run_start < order.len() {
            let first = *order.get(run_start).ok_or_else(bad)?;
            let key = *keys.get(first).ok_or_else(bad)?;
            let run_end = run_start
                + order
                    .get(run_start..)
                    .unwrap_or_default()
                    .partition_point(|&i| keys.get(i) == Some(&key));
            let found = if all_new {
                None
            } else {
                let fields: [u64; 4] = key.into();
                self.lookup(self.g.t.edge_idx, &varint::pack(&fields), None)?
            };
            match found {
                Some(e) => {
                    for &i in order.get(run_start..run_end).unwrap_or_default() {
                        if let Some(slot) = out.get_mut(i) {
                            *slot = Some(e);
                        }
                    }
                }
                None => fresh.push(run_start),
            }
            run_start = run_end;
        }
        // Log records in spec order of each run's first occurrence.
        fresh.sort_by_key(|&r| order.get(r).copied());
        let (mut ek, mut sk, mut tk) = (Vec::new(), Vec::new(), Vec::new());
        for &r in &fresh {
            let first = *order.get(r).ok_or_else(bad)?;
            let key = *keys.get(first).ok_or_else(bad)?;
            let (ty, val, src, tgt) = key;
            let e = self.append(Record::Edge { ty, val, src, tgt }, 0)?;
            ek.push([ty, val, src, tgt, e.id]);
            sk.push([src, ty, e.id]);
            tk.push([tgt, ty, e.id]);
            self.state.edge_delta += 1;
            for &i in order.get(r..).unwrap_or_default() {
                if keys.get(i) != Some(&key) {
                    break;
                }
                if let Some(slot) = out.get_mut(i) {
                    *slot = Some(e);
                }
            }
        }
        let t = self.g.t;
        ek.sort_unstable();
        self.put_sorted(t.edge_idx, ek.iter().map(|k| &k[..]))?;
        sk.sort_unstable();
        self.put_sorted(t.src_idx, sk.iter().map(|k| &k[..]))?;
        tk.sort_unstable();
        self.put_sorted(t.tgt_idx, tk.iter().map(|k| &k[..]))?;
        out.into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or(GraphError::Corrupt("edge batch left a spec unresolved"))
    }

    /// Sets property `key` of `parent` (0 = the graph). Setting the current value is a
    /// no-op; a new value supersedes the old property, ending its sub-properties.
    ///
    /// # Errors
    /// [`GraphError::NotFound`] if `parent` is not live; [`GraphError::ReadOnly`] in a read txn.
    pub fn set(&mut self, parent: LogId, key: &[u8], val: &[u8]) -> Result<Entry> {
        if parent != 0 {
            self.live(parent, "entry")?;
        }
        let (k0, v0) = (self.known(key)?, self.known(val)?);
        let cur = match k0 {
            Some(k) => self.lookup(self.g.t.prop_idx, &varint::pack(&[parent, k]), None)?,
            None => None,
        };
        if let Some(
            c @ Entry {
                record: Record::Prop { val: cv, .. },
                ..
            },
        ) = cur
            && Some(cv) == v0
        {
            return Ok(c);
        }
        let (key, val) = (self.intern_known(key, k0)?, self.intern_known(val, v0)?);
        let e = self.append(Record::Prop { parent, key, val }, cur.map_or(0, |c| c.id))?;
        self.put_idx(self.g.t.prop_idx, &[parent, key, e.id])?;
        if self.indexed()?.contains(&key) {
            self.put_idx(self.g.t.val_idx, &[key, val, e.id])?;
        }
        Ok(e)
    }

    /// Indexes property `key` by value from now on, filling the index from the log, so
    /// `n(key='val')` finds the holders without a projection or a scan. Each later write
    /// of `key` adds an index entry; other keys pay nothing. A [`reset`](Self::reset)
    /// forgets the declaration.
    ///
    /// # Errors
    /// [`GraphError::ReadOnly`] in a read txn; [`GraphError::Value`] in a nested one.
    pub fn index_values(&mut self, key: &[u8]) -> Result<()> {
        if self.parent.is_some() {
            return Err(GraphError::Value(
                "index_values needs a top-level txn".into(),
            ));
        }
        let key = self.intern(key)?;
        if self.indexed_keys()?.contains(&key) {
            return Ok(());
        }
        self.kv_put(INDEXED, &varint::pack(&[key]), b"")?;
        // ponytail: scans the whole log once per declaration; fine while declarations are rare
        let mut rows = Vec::new();
        for e in self.log(1, None)? {
            let e = e?;
            if let Record::Prop { key: k, val, .. } = e.record
                && k == key
            {
                rows.push([key, val, e.id]);
            }
        }
        rows.sort_unstable();
        self.put_sorted(self.g.t.val_idx, rows.iter().map(|r| &r[..]))?;
        self.indexed = None;
        Ok(())
    }

    /// Keys declared with [`index_values`](Self::index_values).
    ///
    /// # Errors
    /// Fails on storage errors or corrupt data.
    pub(crate) fn indexed_keys(&self) -> Result<Vec<StrId>> {
        self.kv_iter(INDEXED, b"")?
            .map(|kv| varint::last(kv?.0))
            .collect()
    }

    /// [`indexed_keys`](Self::indexed_keys), cached for this txn.
    ///
    /// # Errors
    /// Fails on storage errors or corrupt data.
    fn indexed(&mut self) -> Result<&[StrId]> {
        if self.indexed.is_none() {
            self.indexed = Some(self.indexed_keys()?);
        }
        Ok(self.indexed.as_deref().unwrap_or_default())
    }

    /// Removes property `key` of `parent`. Returns whether it existed.
    ///
    /// # Errors
    /// [`GraphError::ReadOnly`] in a read txn.
    pub fn unset(&mut self, parent: LogId, key: &[u8]) -> Result<bool> {
        match self.prop(parent, key, None)? {
            Some(p) => self.delete(p.id).map(|_| true),
            None => Ok(false),
        }
    }

    /// Deletes a live node, edge, or property, cascading to its properties and, for a
    /// node, its edges. Returns the deletion's log ID.
    ///
    /// # Errors
    /// [`GraphError::NotFound`] if `id` is not live; [`GraphError::ReadOnly`] in a read txn.
    pub fn delete(&mut self, id: LogId) -> Result<LogId> {
        self.live(id, "entry")?;
        Ok(self.append(Record::Deletion { target: id }, id)?.id)
    }

    /// Stores `value` under `key` in `domain`. Not logged: no history, not in views.
    ///
    /// # Errors
    /// [`GraphError::ReadOnly`] in a read txn; LMDB rejects keys over ~500 bytes.
    pub fn kv_put(&mut self, domain: &[u8], key: &[u8], value: &[u8]) -> Result<()> {
        let mut k = varint::pack(&[self.intern(domain)?]);
        k.extend_from_slice(key);
        let t = self.g.t;
        Ok(t.kv.put(self.rw()?, &k, value)?)
    }

    /// Appends `items` to the persistent queue `domain`, which lives in the kv store
    /// (do not also use `domain` with [`kv_put`](Self::kv_put)).
    ///
    /// # Errors
    /// [`GraphError::ReadOnly`] in a read txn.
    pub fn fifo_push(&mut self, domain: &[u8], items: &[&[u8]]) -> Result<()> {
        let prefix = varint::pack(&[self.intern(domain)?]);
        let t = self.g.t;
        let mut next = match t
            .kv
            .rev_prefix_iter(self.ro(), &prefix)?
            .next()
            .transpose()?
        {
            Some((k, _)) => varint::last(k)?
                .checked_add(1)
                .ok_or(GraphError::Corrupt("fifo index overflow"))?,
            None => 1,
        };
        for item in items {
            let mut k = prefix.clone();
            varint::push(&mut k, next);
            t.kv.put(self.rw()?, &k, item)?;
            next = next
                .checked_add(1)
                .ok_or(GraphError::Corrupt("fifo index overflow"))?;
        }
        Ok(())
    }

    /// Removes and returns up to `n` items from the front of queue `domain`.
    ///
    /// # Errors
    /// [`GraphError::ReadOnly`] in a read txn.
    pub fn fifo_pop(&mut self, domain: &[u8], n: usize) -> Result<Vec<Vec<u8>>> {
        self.rw()?;
        let items: Vec<(Vec<u8>, Vec<u8>)> = self
            .kv_iter(domain, b"")?
            .take(n)
            .map(|kv| kv.map(|(k, v)| (k.to_vec(), v.to_vec())))
            .collect::<Result<_>>()?;
        for (k, _) in &items {
            self.kv_del(domain, k)?;
        }
        Ok(items.into_iter().map(|(_, v)| v).collect())
    }

    /// Removes `key` from `domain`. Returns whether it existed.
    ///
    /// # Errors
    /// [`GraphError::ReadOnly`] in a read txn.
    pub fn kv_del(&mut self, domain: &[u8], key: &[u8]) -> Result<bool> {
        self.rw()?;
        let Some(d) = self.string_id(domain)? else {
            return Ok(false);
        };
        let mut k = varint::pack(&[d]);
        k.extend_from_slice(key);
        let t = self.g.t;
        Ok(t.kv.delete(self.rw()?, &k)?)
    }

    /// Erases everything: the graph is empty and the next log ID is 1.
    ///
    /// # Errors
    /// [`GraphError::ReadOnly`] in a read txn.
    pub fn reset(&mut self) -> Result<()> {
        let t = self.g.t;
        let w = self.rw()?;
        for table in t.all() {
            table.clear(w)?;
        }
        self.state = State {
            begin: 1,
            next_log: 1,
            reset: true,
            ..State::default()
        };
        self.strs.clear();
        self.old_live.clear();
        self.new_live.clear();
        self.indexed = None;
        Ok(())
    }

    /// Starts a nested write transaction. Committing it folds its changes into this one;
    /// dropping it discards them.
    ///
    /// # Errors
    /// [`GraphError::ReadOnly`] in a read txn.
    pub fn nested(&mut self) -> Result<Txn<'_>> {
        let g = self.g;
        let Inner::Rw(parent) = &mut self.inner else {
            return Err(GraphError::ReadOnly);
        };
        self.old_live.clear();
        self.new_live.clear();
        Ok(Txn {
            g,
            inner: Inner::Rw(g.env.nested_write_txn(parent)?),
            state: self.state,
            parent: Some(&mut self.state),
            strs: StrCache::default(),
            old_live: HashSet::default(),
            new_live: Vec::new(),
            indexed: None,
            _ticket: None,
        })
    }

    /// Commits. A top-level write also records live counts for [`counts`](Self::counts).
    ///
    /// # Errors
    /// Fails if LMDB cannot commit; the changes are then discarded.
    pub fn commit(mut self) -> Result<()> {
        if self.parent.is_none() && matches!(self.inner, Inner::Rw(_)) {
            let end = self.next_id()?;
            if end > self.state.begin {
                let (nodes, edges) = match self.g.t.txnlog.last(self.ro())? {
                    Some((_, mut v)) => (varint::take(&mut v)?, varint::take(&mut v)?),
                    None => (0, 0),
                };
                let bad = || GraphError::Corrupt("count out of range");
                let nodes = nodes
                    .checked_add_signed(self.state.node_delta)
                    .ok_or_else(bad)?;
                let edges = edges
                    .checked_add_signed(self.state.edge_delta)
                    .ok_or_else(bad)?;
                let t = self.g.t;
                t.txnlog.put_with_flags(
                    self.rw()?,
                    PutFlags::APPEND,
                    &varint::pack(&[end]),
                    &varint::pack(&[nodes, edges]),
                )?;
            }
        }
        let g = self.g;
        let Txn {
            inner,
            state,
            parent,
            _ticket: ticket,
            ..
        } = self;
        match inner {
            Inner::Ro(t) => drop(t),
            Inner::Rw(t) => {
                t.commit()?;
                // Other commits only append to the log, and a projection advances over
                // them; a reset reuses log IDs, so one from before it is useless.
                if parent.is_none() && state.reset {
                    g.epoch.fetch_add(1, Ordering::AcqRel);
                    g.drop_projection();
                }
            }
        }
        drop(ticket);
        if let Some(p) = parent {
            *p = state;
        }
        Ok(())
    }
}

/// 64-bit FNV-1a: a stable hash for the string index (collisions are re-checked).
fn fnv64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[cfg(test)]
#[expect(clippy::missing_panics_doc, reason = "tests panic to fail")]
mod tests;
