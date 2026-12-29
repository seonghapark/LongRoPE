import json
import os
import time
import traceback

import gdb


rank = int(os.environ["RS_OWNER_GDB_RANK"])
log = open(os.path.join(os.environ["RS_TRACE_DIR"], f"owner_{rank:05d}.jsonl"), "x", buffering=1)
inferior = lambda: gdb.selected_inferior()
probes = []
generation = {}
destroy = {}
lists = {}
wrappers = {}
impls = {}
active_enqueue = {}
collectives = {}
ipc_exchanges = {}


def thread_id():
    return gdb.selected_thread().ptid[1]


def emit(kind, **fields):
    thread = gdb.selected_thread()
    tid = thread.ptid[1] if thread else None
    log.write(json.dumps(dict(kind=kind, rank_id=rank, ns=int(time.time() * 1_000_000_000),
                              tid=tid, collective=collectives.get(tid),
                              ipc_exchange=ipc_exchanges.get(tid),
                              **fields)) + "\n")


def reg(name):
    return int(gdb.parse_and_eval("$" + name))


def words(address, count):
    if not count:
        return []
    data = bytes(inferior().read_memory(address, 8 * count))
    return [int.from_bytes(data[i:i + 8], "little") for i in range(0, len(data), 8)]


def native(handle, record=None):
    if record is None:
        record = generation.get(handle, {})
    return dict(event_handle=handle, event_generation=record.get("event_generation"),
                ze_pool_handle=record.get("ze_pool_handle"), alive=record.get("alive"),
                oneccl_pool_id=record.get("oneccl_pool_id"))


def vector(addr, width=1):
    begin, end, _ = words(addr, 3)
    if end < begin or (end - begin) % (8 * width):
        raise ValueError(f"invalid vector bounds: {begin:#x} .. {end:#x}")
    count = (end - begin) // (8 * width)
    return begin, count, words(begin, min(64, count) * width)


def observe_list(path, owner, addr):
    width = 1 if path == "oneCCL" else 2
    storage, count, values = vector(addr, width)
    key = path, owner, addr
    old = lists.get(key, {})
    current = {}
    for slot in range(min(64, count)):
        identity = tuple(values[slot * width:(slot + 1) * width])
        previous = old.get(slot)
        if previous is not None and tuple(previous["identity"]) == identity:
            current[slot] = dict(previous, slot_address=storage + slot * 8 * width)
            continue
        if previous is not None:
            emit("dep_not_in_slot", **previous)
        impl = impls.get(identity[0]) if width == 2 else None
        reference = (impl["reference"] if impl else None) if width == 2 else native(identity[0])
        current[slot] = dict(path=path, owner_id=owner, list_id=addr, slot=slot,
                             slot_address=storage + slot * 8 * width,
                             identity=identity, reference=reference)
        emit("dep_stored", **current[slot])
    for slot in old.keys() - current.keys():
        emit("dep_not_in_slot", **old[slot])
    lists[key] = current
    return dict(list_id=addr, storage=storage, count=count, slots=list(current.values()))


def list_owner_end(path, owner):
    for key in list(lists):
        if key[:2] == (path, owner):
            records = lists.pop(key)
            emit("dep_owner_end", path=path, owner_id=owner, list_id=key[2],
                 last_observed=list(records.values()))


def dep_candidates(handle):
    return [dep for slots in lists.values() for dep in slots.values()
            if dep["reference"] and dep["reference"]["event_handle"] == handle]


class Probe(gdb.Breakpoint):
    def __init__(self, spec, kind, callback):
        super().__init__(spec, internal=True)
        self.kind, self.callback = kind, callback

    def stop(self):
        try:
            self.callback()
        except (gdb.error, TypeError, ValueError, OSError) as exc:
            log_probe_error(self.kind, "entry", exc)
        return False


class ReturnProbe(gdb.FinishBreakpoint):
    def __init__(self, kind, callback, **context):
        super().__init__(gdb.newest_frame(), internal=True)
        self.kind, self.callback = kind, callback
        self.context = context

    def stop(self):
        returned = None
        try:
            returned = reg("rax")
            self.callback(returned)
        except (gdb.error, TypeError, ValueError, OSError) as exc:
            log_probe_error(self.kind, "return", exc, returned=returned, **self.context)
        return False

    def out_of_scope(self):
        emit("return_not_seen", probe=self.kind, **self.context)


def log_probe_error(probe, phase, exc, **context):
    emit("probe_error", probe=probe, phase=phase, error_type=type(exc).__name__,
         error=str(exc), traceback=traceback.format_exc(), context=context,
         tracked_generations=len(generation), pending_destroys=len(destroy))


def frame_stack():
    return gdb.execute("bt 18", to_string=True)


def ur_import():
    handle, props, result = reg("rdi"), reg("rdx"), reg("rcx")
    event = native(handle)
    # Keep the properties address and the standard base header/top-level ownership flag.
    prop_bytes = bytes(inferior().read_memory(props, 17)).hex() if props else None
    def finish(rc):
        wrapper = words(result, 1)[0] if rc == 0 else None
        if wrapper:
            wrappers[wrapper] = event
        emit("ur_import", rc=rc, wrapper=wrapper, properties=prop_bytes, **event)

    ReturnProbe("ur_import", finish)


def ur_get():
    wrapper, output = reg("rdi"), reg("rsi")
    ReturnProbe("ur_get", lambda rc: emit(
        "ur_get", wrapper=wrapper, rc=rc,
        **(native(words(output, 1)[0]) if rc == 0 else {})))


def ur_enqueue():
    thread = thread_id()
    if thread not in collectives:
        return
    queue, kernel = reg("rdi"), reg("rsi")
    _, _, count, dep, _ = words(reg("rsp"), 5)
    count &= 0xffffffff
    args = words(dep, min(64, count))
    record = dict(queue=queue, kernel=kernel, list_id=dep, count=count,
                  slots=[dict(slot=i, wrapper=w, reference=wrappers.get(w)) for i, w in enumerate(args)])
    emit("ur_enqueue", **record)
    previous = active_enqueue.get(thread)
    active_enqueue[thread] = record

    def finish(rc):
        if previous is None:
            active_enqueue.pop(thread, None)
        else:
            active_enqueue[thread] = previous
        emit("ur_enqueue_return", rc=rc, list_id=dep)

    ReturnProbe("ur_enqueue", finish, list_id=dep)


def ipc_exchange():
    tid = thread_id()
    exchange = dict(comm=reg("rdi"), stream=reg("rsi"), observed_ns=int(time.time() * 1e9))
    previous = ipc_exchanges.get(tid)
    ipc_exchanges[tid] = exchange
    emit("ipc_exchange_enter", stack=frame_stack())

    def finish(_):
        emit("ipc_exchange_return")
        if previous is None:
            ipc_exchanges.pop(tid, None)
        else:
            ipc_exchanges[tid] = previous

    ReturnProbe("ipc_exchange", finish)


def sycl_impl_create():
    impl, wrapper = reg("rdi"), reg("rsi")
    impls[impl] = dict(wrapper=wrapper, reference=wrappers.get(wrapper))
    emit("sycl_impl_create", impl=impl, **impls[impl])


def sycl_impl_end():
    impl = reg("rdi")
    emit("sycl_impl_end", impl=impl, last_binding=impls.pop(impl, None))


def sycl_dep():
    handler = reg("rdi")
    handler_impl = words(handler + 8, 1)[0]
    addr = handler_impl + 0x1f8
    observe_list("SYCL", handler, addr)
    ReturnProbe("sycl_dep", lambda _: observe_list("SYCL", handler, addr),
                owner_id=handler, list_id=addr)


def sycl_native():
    impl = reg("rdi")
    ReturnProbe("sycl_native", lambda handle: emit("sycl_native", impl=impl, **native(handle)))


def ccl_pool_get():
    pool = reg("rdi")

    def record_get(handle):
        if handle in generation:
            generation[handle]["oneccl_pool_id"] = pool
        emit("pool_get", **dict(native(handle), oneccl_pool_id=pool))

    ReturnProbe("pool_get", record_get, oneccl_pool_id=pool)


def ccl_pool_put():
    pool, handle = reg("rdi"), reg("rsi")
    emit("pool_put", **dict(native(handle), oneccl_pool_id=pool))


def ccl_entry_create():
    entry, schedule, source = (reg(r) for r in ("rdi", "rsi", "rdx"))
    emit("entry_create", entry=entry, schedule=schedule, source_list_id=source)
    # Build-specific vector member, confirmed by both list accessor disassemblies.
    ReturnProbe("entry_create", lambda _: observe_list("oneCCL", entry, entry + 0x100),
                owner_id=entry)


def install():
    maps = {}
    with open(f"/proc/{inferior().pid}/maps") as stream:
        for line in stream:
            fields = line.rstrip().split(maxsplit=5)
            if len(fields) == 6 and fields[2] == "00000000" and fields[5].startswith("/"):
                maps[os.path.basename(fields[5])] = (int(fields[0].split("-")[0], 16), fields[5])

    def add(lib, offset, symbol, kind, callback):
        if lib not in maps:
            emit("probe_unavailable", probe=kind, library=lib)
            return
        base, path = maps[lib]
        addr = base + offset
        actual = gdb.execute(f"info symbol {addr:#x}", to_string=True).strip()
        if not actual.startswith((symbol + "(", symbol + " in section ")):
            emit("probe_unavailable", probe=kind, library=path, expected=symbol, actual=actual)
            return
        probes.append(Probe(f"*{addr:#x}", kind, callback))
        emit("probe_ready", probe=kind, library=path, address=addr, symbol=actual)

    ccl = "libccl.so.1.0"
    add(ccl, 0x2d8c540, "do_ipc_exchange", "ipc_exchange", ipc_exchange)
    mpi = "libmpi.so.12.5.0" if "libmpi.so.12.5.0" in maps else "libmpi.so.12"
    add(mpi, 0x25f7720, "MPIR_Abort", "mpi_abort",
        lambda: emit("mpi_abort", stack=frame_stack()))
    add(ccl, 0x2718590, "ccl::host_event_impl::~host_event_impl", "owner_end",
        lambda: emit("owner_end", owner=reg("rdi")))
    add(ccl, 0x27c5f00, "ccl::recycle_storage::store_events", "recycle_store",
        lambda: emit("recycle_store", storage=reg("rdi"), oneccl_pool_id=reg("rsi"),
                     events=[words(reg(r), 2) for r in ("rdx", "rcx")]))
    add(ccl, 0x291bce0, "ccl::ze::dynamic_event_pool::get_event", "pool_get", ccl_pool_get)
    add(ccl, 0x291d1c0, "ccl::ze::dynamic_event_pool::put_event", "pool_put", ccl_pool_put)
    add(ccl, 0x28a7a80, "ze_base_entry::ze_base_entry", "entry_create",
        ccl_entry_create)
    for offset, fn in [(0x29340f0, "get_comp_list"), (0x29341a0, "get_copy_list")]:
        add(ccl, offset, f"ccl::ze::list_manager::{fn}", fn,
            lambda name=fn: emit(name, manager=reg("rdi"), entry=reg("rsi"),
                                 **observe_list("oneCCL", reg("rsi"), reg("rdx"))))
    add(ccl, 0x28a8140, "ze_base_entry::~ze_base_entry", "entry_end",
        lambda: list_owner_end("oneCCL", reg("rdi")))

    sycl = "libsycl.so.9" if "libsycl.so.9" in maps else "libsycl.so.9.0.0"
    add(sycl, 0x331c20, "sycl::_V1::handler::depends_on", "sycl_dep", sycl_dep)
    add(sycl, 0x329dd0, "sycl::_V1::handler::~handler", "sycl_handler_end",
        lambda: list_owner_end("SYCL", reg("rdi")))
    add(sycl, 0x20e310, "sycl::_V1::detail::event_impl::~event_impl", "sycl_impl_end", sycl_impl_end)
    add(sycl, 0x20ecd0, "sycl::_V1::detail::event_impl::event_impl", "sycl_impl_create", sycl_impl_create)
    add(sycl, 0x2105c0, "sycl::_V1::detail::event_impl::getNative", "sycl_native", sycl_native)

    for stem, offsets in (
        ("libur_adapter_level_zero.so.0", (0xde6d0, 0xddc60, 0xd7b50, 0xdcf10, 0x12d5c0)),
        ("libur_adapter_level_zero_v2.so.0", (0x101170, 0x100fe0, 0xffa00, 0xffa10, 0x120020)),
    ):
        lib = stem if stem in maps else stem + ".12.0"
        if lib not in maps:
            continue
        for offset, fn, hook in zip(offsets,
            ("EventCreateWithNativeHandle", "EventGetNativeHandle", "EventRetain", "EventRelease",
             "EnqueueKernelLaunch"),
            (ur_import, ur_get, lambda: emit("ur_retain", wrapper=reg("rdi")),
             lambda: emit("ur_release", wrapper=reg("rdi")), ur_enqueue)):
            add(lib, offset, f"ur::level_zero::ur{fn}", fn, hook)
    if not any(lib.startswith("libur_adapter_level_zero") for lib in maps):
        emit("probe_unavailable", probe="ur", library="Level Zero UR adapter")


def site():
    step, call, rc, obj, a, wait = (reg(r) for r in ("rdi", "rsi", "rdx", "rcx", "r8", "r9"))
    if step == 0:
        install()
    elif step == 1:
        if rc == 0:
            generation[a] = dict(event_generation=call, ze_pool_handle=obj, alive=True)
        emit("ze_create", api_call_id=call, rc=rc,
             **dict(native(a), ze_pool_handle=obj), stack=frame_stack())
    elif step == 2:
        destroy[call] = (obj, generation.get(obj))
        emit("ze_destroy_enter", api_call_id=call, **native(obj), stack=frame_stack())
    elif step == 3:
        handle, old = destroy.pop(call, (None, None))
        if rc == 0 and old is not None:
            old["alive"] = False
        emit("ze_destroy_return", api_call_id=call, rc=rc, **native(handle, old or {}),
             last_observed_dependents=dep_candidates(handle))
    elif step == 4:
        handles = words(wait, min(64, rc))
        candidates = dep_candidates(handles[1]) if len(handles) > 1 else []
        emit("ze_collective_launch", api_call_id=call, command_list=obj, signal=native(a), wait_list=wait,
             slots=[native(h) for h in handles],
             wait1_address_candidates=candidates,
             wait1_same_storage=[dep for dep in candidates
                                 if dep["path"] == "oneCCL" and dep["slot_address"] == wait + 8],
             enclosing_ur_enqueue=active_enqueue.get(thread_id()),
             stack=frame_stack())
    elif step == 5:
        emit("ze_collective_return", api_call_id=call, rc=rc)
    elif step in (6, 7):
        tid = thread_id()
        if rc == 0:
            collectives[tid] = dict(path="FSDP" if step == 6 else "DTENSOR", sequence=call)
        emit("collective_marker", phase=rc)
        if rc != 0:
            collectives.pop(tid, None)


def stopped(event):
    if isinstance(event, gdb.SignalEvent):
        emit("signal", signal=event.stop_signal, stack=frame_stack())


gdb.events.stop.connect(stopped)
probes.append(Probe("rs_owner_site", "native", site))
emit("started")
