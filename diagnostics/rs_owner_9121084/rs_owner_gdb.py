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


def emit(kind, **fields):
    thread = gdb.selected_thread()
    log.write(json.dumps(dict(kind=kind, rank_id=rank, ns=int(time.time() * 1_000_000_000),
                              tid=thread.ptid[1] if thread else None,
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


def vector(addr):
    begin, end, _ = words(addr, 3)
    if end < begin or (end - begin) % 8:
        raise ValueError(f"invalid vector bounds: {begin:#x} .. {end:#x}")
    return dict(vector=addr, storage=begin, count=(end - begin) // 8,
                slots=[native(h) for h in words(begin, min(64, (end - begin) // 8))])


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
    ReturnProbe("ur_import", lambda rc: emit(
        "ur_import", rc=rc, wrapper=words(result, 1)[0] if rc == 0 else None,
        properties=prop_bytes, **event))


def ur_get():
    wrapper, output = reg("rdi"), reg("rsi")
    ReturnProbe("ur_get", lambda rc: emit(
        "ur_get", wrapper=wrapper, rc=rc,
        **(native(words(output, 1)[0]) if rc == 0 else {})))


def ur_enqueue():
    queue, kernel = reg("rdi"), reg("rsi")
    _, _, count, dep, _ = words(reg("rsp"), 5)
    count &= 0xffffffff
    emit("ur_enqueue", queue=queue, kernel=kernel, list=dep, count=count,
         wrappers=words(dep, min(64, count)))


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
    emit("entry_create", entry=entry, schedule=schedule, **vector(source))
    # Build-specific vector member, confirmed by both list accessor disassemblies.
    ReturnProbe("entry_create", lambda _: emit("entry_deps_stored", entry=entry,
                                              **vector(entry + 0x100)))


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
        if not actual.startswith(symbol + "("):
            emit("probe_unavailable", probe=kind, library=path, expected=symbol, actual=actual)
            return
        probes.append(Probe(f"*{addr:#x}", kind, callback))
        emit("probe_ready", probe=kind, library=path, address=addr, symbol=actual)

    ccl = "libccl.so.1.0"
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
            lambda name=fn: emit(name, manager=reg("rdi"), entry=reg("rsi"), **vector(reg("rdx"))))
    add(ccl, 0x28a8140, "ze_base_entry::~ze_base_entry", "entry_end",
        lambda: emit("entry_end", entry=reg("rdi")))

    sycl = "libsycl.so.9" if "libsycl.so.9" in maps else "libsycl.so.9.0.0"
    add(sycl, 0x331c20, "sycl::_V1::handler::depends_on", "sycl_dep",
        lambda: emit("sycl_dep", handler=reg("rdi"), impl_control=words(reg("rsi"), 2)))
    add(sycl, 0x329dd0, "sycl::_V1::handler::~handler", "sycl_handler_end",
        lambda: emit("sycl_handler_end", handler=reg("rdi")))
    add(sycl, 0x20e310, "sycl::_V1::detail::event_impl::~event_impl", "sycl_impl_end",
        lambda: emit("sycl_impl_end", impl=reg("rdi")))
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
        emit("ze_destroy_return", api_call_id=call, rc=rc, **native(handle, old or {}))
    elif step == 4:
        emit("ze_rs2_launch", api_call_id=call, command_list=obj, signal=native(a), wait_list=wait,
             slots=[native(h) for h in words(wait, min(64, rc))], stack=frame_stack())
    elif step == 5:
        emit("ze_rs2_return", api_call_id=call, rc=rc)
    elif step == 6:
        emit("rs2", phase=rc)


def stopped(event):
    if isinstance(event, gdb.SignalEvent):
        emit("signal", signal=event.stop_signal, stack=frame_stack())


gdb.events.stop.connect(stopped)
probes.append(Probe("rs_owner_site", "native", site))
emit("started")
