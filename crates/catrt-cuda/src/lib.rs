#![allow(non_snake_case)]
//! Pure-Rust CUDA Driver API (`libcuda.so.1`) wrapper for SM70 V100 TP=2 execution.
//! Zero C/C++ glue, zero libc crate needed — resolves symbols directly via POSIX `dlopen`/`dlsym`.

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::marker::PhantomData;
use std::ptr;
use std::sync::OnceLock;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUdeviceptr = u64;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
pub const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
pub const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: c_int = 9;

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: c_int = 2;

macro_rules! cuda_api {
    ( $( $name:ident ( $( $arg:ident : $ty:ty ),* ) -> $ret:ty ; )* ) => {
        pub struct CudaDriver {
            $( pub $name: unsafe extern "C" fn( $( $ty ),* ) -> $ret, )*
        }

        unsafe impl Send for CudaDriver {}
        unsafe impl Sync for CudaDriver {}

        impl CudaDriver {
            fn load() -> Result<Self, String> {
                let lib_name = CString::new("libcuda.so.1").unwrap();
                let handle = unsafe { dlopen(lib_name.as_ptr(), RTLD_NOW) };
                if handle.is_null() {
                    let err = unsafe {
                        let p = dlerror();
                        if p.is_null() { "unknown dlopen error".to_string() }
                        else { CStr::from_ptr(p).to_string_lossy().into_owned() }
                    };
                    return Err(format!("dlopen(libcuda.so.1) failed: {err}"));
                }
                unsafe {
                    Ok(Self {
                        $(
                            $name: {
                                let sym = CString::new(stringify!($name)).unwrap();
                                let ptr = dlsym(handle, sym.as_ptr());
                                if ptr.is_null() {
                                    return Err(format!("dlsym({}) failed", stringify!($name)));
                                }
                                std::mem::transmute(ptr)
                            },
                        )*
                    })
                }
            }
        }
    };
}

cuda_api! {
    cuInit(flags: c_uint) -> CUresult;
    cuDeviceGetCount(count: *mut c_int) -> CUresult;
    cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult;
    cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
    cuDeviceCanAccessPeer(can: *mut c_int, dev: CUdevice, peer: CUdevice) -> CUresult;
    cuDevicePrimaryCtxRetain(pctx: *mut CUcontext, dev: CUdevice) -> CUresult;
    cuDevicePrimaryCtxRelease_v2(dev: CUdevice) -> CUresult;
    cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
    cuCtxGetCurrent(pctx: *mut CUcontext) -> CUresult;
    cuCtxSynchronize() -> CUresult;
    cuCtxEnablePeerAccess(peer_ctx: CUcontext, flags: c_uint) -> CUresult;
    cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult;
    cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
    cuMemFree_v2(dptr: CUdeviceptr) -> CUresult;
    cuMemHostAlloc(pp: *mut *mut c_void, bytesize: usize, flags: c_uint) -> CUresult;
    cuMemFreeHost(p: *mut c_void) -> CUresult;
    cuMemHostGetDevicePointer_v2(pdptr: *mut CUdeviceptr, p: *mut c_void, flags: c_uint) -> CUresult;
    cuMemcpyHtoD_v2(dst: CUdeviceptr, src: *const c_void, bytes: usize) -> CUresult;
    cuMemcpyDtoH_v2(dst: *mut c_void, src: CUdeviceptr, bytes: usize) -> CUresult;
    cuMemcpyDtoD_v2(dst: CUdeviceptr, src: CUdeviceptr, bytes: usize) -> CUresult;
    cuMemcpyHtoDAsync_v2(dst: CUdeviceptr, src: *const c_void, bytes: usize, s: CUstream) -> CUresult;
    cuMemcpyDtoHAsync_v2(dst: *mut c_void, src: CUdeviceptr, bytes: usize, s: CUstream) -> CUresult;
    cuMemcpyDtoDAsync_v2(dst: CUdeviceptr, src: CUdeviceptr, bytes: usize, s: CUstream) -> CUresult;
    cuMemsetD8Async(dst: CUdeviceptr, val: u8, n: usize, s: CUstream) -> CUresult;
    cuMemsetD32_v2(dst: CUdeviceptr, val: u32, n: usize) -> CUresult;
    cuMemsetD32Async(dst: CUdeviceptr, val: u32, n: usize, s: CUstream) -> CUresult;
    cuStreamCreate(ph: *mut CUstream, flags: c_uint) -> CUresult;
    cuStreamDestroy_v2(s: CUstream) -> CUresult;
    cuStreamSynchronize(s: CUstream) -> CUresult;
    cuStreamWaitEvent(s: CUstream, e: CUevent, flags: c_uint) -> CUresult;
    cuEventCreate(ph: *mut CUevent, flags: c_uint) -> CUresult;
    cuEventDestroy_v2(e: CUevent) -> CUresult;
    cuEventRecord(e: CUevent, s: CUstream) -> CUresult;
    cuEventSynchronize(e: CUevent) -> CUresult;
    cuEventElapsedTime(ms: *mut f32, start: CUevent, end: CUevent) -> CUresult;
    cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
    cuModuleUnload(module: CUmodule) -> CUresult;
    cuModuleGetFunction(hfunc: *mut CUfunction, hmod: CUmodule, name: *const c_char) -> CUresult;
    cuFuncSetAttribute(hfunc: CUfunction, attrib: c_int, value: c_int) -> CUresult;
    cuLaunchKernel(
        f: CUfunction,
        gx: c_uint, gy: c_uint, gz: c_uint,
        bx: c_uint, by: c_uint, bz: c_uint,
        shared_mem_bytes: c_uint,
        stream: CUstream,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void
    ) -> CUresult;
    cuStreamBeginCapture_v2(s: CUstream, mode: c_int) -> CUresult;
    cuStreamEndCapture(s: CUstream, ph_graph: *mut CUgraph) -> CUresult;
    cuGraphInstantiateWithFlags(ph_exec: *mut CUgraphExec, h_graph: CUgraph, flags: u64) -> CUresult;
    cuGraphLaunch(h_exec: CUgraphExec, s: CUstream) -> CUresult;
    cuGraphExecDestroy(h_exec: CUgraphExec) -> CUresult;
    cuGraphDestroy(h_graph: CUgraph) -> CUresult;
    cuGetErrorName(error: CUresult, pstr: *mut *const c_char) -> CUresult;
}

static DRIVER: OnceLock<Result<CudaDriver, String>> = OnceLock::new();

pub fn driver() -> Result<&'static CudaDriver, String> {
    match DRIVER.get_or_init(|| {
        let d = CudaDriver::load()?;
        let r = unsafe { (d.cuInit)(0) };
        if r != CUDA_SUCCESS {
            return Err(format!("cuInit failed with code {r}"));
        }
        Ok(d)
    }) {
        Ok(d) => Ok(d),
        Err(e) => Err(e.clone()),
    }
}

#[inline]
pub fn check(res: CUresult, op: &str) -> Result<(), String> {
    if res == CUDA_SUCCESS {
        return Ok(());
    }
    let name = if let Ok(d) = driver() {
        let mut p: *const c_char = ptr::null();
        unsafe {
            if (d.cuGetErrorName)(res, &mut p) == CUDA_SUCCESS && !p.is_null() {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            } else {
                format!("CUresult({res})")
            }
        }
    } else {
        format!("CUresult({res})")
    };
    Err(format!("CUDA error in {op}: {name} ({res})"))
}

pub struct CudaContext {
    pub ordinal: i32,
    pub device: CUdevice,
    pub raw: CUcontext,
}

unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    pub fn retain_primary(ordinal: i32) -> Result<Self, String> {
        let d = driver()?;
        let mut dev: CUdevice = 0;
        check(unsafe { (d.cuDeviceGet)(&mut dev, ordinal) }, "cuDeviceGet")?;
        let mut ctx: CUcontext = ptr::null_mut();
        check(unsafe { (d.cuDevicePrimaryCtxRetain)(&mut ctx, dev) }, "cuDevicePrimaryCtxRetain")?;
        check(unsafe { (d.cuCtxSetCurrent)(ctx) }, "cuCtxSetCurrent")?;
        Ok(Self { ordinal, device: dev, raw: ctx })
    }

    pub fn bind(&self) -> Result<(), String> {
        let d = driver()?;
        check(unsafe { (d.cuCtxSetCurrent)(self.raw) }, "cuCtxSetCurrent")
    }

    pub fn enable_peer(&self, peer: &CudaContext) -> Result<bool, String> {
        let d = driver()?;
        let mut can: c_int = 0;
        check(unsafe { (d.cuDeviceCanAccessPeer)(&mut can, self.device, peer.device) }, "cuDeviceCanAccessPeer")?;
        if can == 0 {
            return Ok(false);
        }
        self.bind()?;
        let r = unsafe { (d.cuCtxEnablePeerAccess)(peer.raw, 0) };
        // CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704
        if r == CUDA_SUCCESS || r == 704 {
            Ok(true)
        } else {
            check(r, "cuCtxEnablePeerAccess").map(|_| false)
        }
    }

    pub fn mem_info(&self) -> Result<(usize, usize), String> {
        self.bind()?;
        let d = driver()?;
        let (mut free, mut total) = (0usize, 0usize);
        check(unsafe { (d.cuMemGetInfo_v2)(&mut free, &mut total) }, "cuMemGetInfo")?;
        Ok((free, total))
    }

    pub fn sync(&self) -> Result<(), String> {
        self.bind()?;
        let d = driver()?;
        check(unsafe { (d.cuCtxSynchronize)() }, "cuCtxSynchronize")
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe {
                let _ = (d.cuDevicePrimaryCtxRelease_v2)(self.device);
            }
        }
    }
}

#[inline]
fn current_ctx() -> Result<CUcontext, String> {
    let d = driver()?;
    let mut ctx: CUcontext = ptr::null_mut();
    check(unsafe { (d.cuCtxGetCurrent)(&mut ctx) }, "cuCtxGetCurrent")?;
    Ok(ctx)
}

#[inline]
unsafe fn bind_ctx_raw(d: &CudaDriver, ctx: CUcontext) {
    if !ctx.is_null() {
        unsafe {
            let _ = (d.cuCtxSetCurrent)(ctx);
        }
    }
}

pub struct CudaStream {
    pub raw: CUstream,
    pub ctx: CUcontext,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new() -> Result<Self, String> {
        let d = driver()?;
        let ctx = current_ctx()?;
        let mut s: CUstream = ptr::null_mut();
        check(unsafe { (d.cuStreamCreate)(&mut s, CU_STREAM_NON_BLOCKING) }, "cuStreamCreate")?;
        Ok(Self { raw: s, ctx })
    }

    pub fn sync(&self) -> Result<(), String> {
        let d = driver()?;
        check(unsafe { (d.cuStreamSynchronize)(self.raw) }, "cuStreamSynchronize")
    }

    pub fn wait_event(&self, ev: &CudaEvent) -> Result<(), String> {
        let d = driver()?;
        check(unsafe { (d.cuStreamWaitEvent)(self.raw, ev.raw, 0) }, "cuStreamWaitEvent")
    }

    pub fn begin_capture(&self) -> Result<(), String> {
        let d = driver()?;
        check(
            unsafe { (d.cuStreamBeginCapture_v2)(self.raw, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "cuStreamBeginCapture",
        )
    }

    pub fn end_capture(&self) -> Result<CudaGraphExec, String> {
        let d = driver()?;
        let mut g: CUgraph = ptr::null_mut();
        check(unsafe { (d.cuStreamEndCapture)(self.raw, &mut g) }, "cuStreamEndCapture")?;
        let mut exec: CUgraphExec = ptr::null_mut();
        let r = unsafe { (d.cuGraphInstantiateWithFlags)(&mut exec, g, 0) };
        unsafe { (d.cuGraphDestroy)(g); }
        check(r, "cuGraphInstantiateWithFlags")?;
        Ok(CudaGraphExec { raw: exec, ctx: self.ctx })
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            if let Ok(d) = driver() {
                unsafe {
                    bind_ctx_raw(d, self.ctx);
                    let _ = (d.cuStreamDestroy_v2)(self.raw);
                }
            }
        }
    }
}

pub struct CudaEvent {
    pub raw: CUevent,
    pub ctx: CUcontext,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub fn new(timing: bool) -> Result<Self, String> {
        let d = driver()?;
        let ctx = current_ctx()?;
        let mut e: CUevent = ptr::null_mut();
        let flags = if timing { 0 } else { CU_EVENT_DISABLE_TIMING };
        check(unsafe { (d.cuEventCreate)(&mut e, flags) }, "cuEventCreate")?;
        Ok(Self { raw: e, ctx })
    }

    pub fn record(&self, stream: &CudaStream) -> Result<(), String> {
        let d = driver()?;
        check(unsafe { (d.cuEventRecord)(self.raw, stream.raw) }, "cuEventRecord")
    }

    pub fn sync(&self) -> Result<(), String> {
        let d = driver()?;
        check(unsafe { (d.cuEventSynchronize)(self.raw) }, "cuEventSynchronize")
    }

    pub fn elapsed_ms(start: &CudaEvent, end: &CudaEvent) -> Result<f32, String> {
        let d = driver()?;
        let mut ms = 0.0f32;
        check(unsafe { (d.cuEventElapsedTime)(&mut ms, start.raw, end.raw) }, "cuEventElapsedTime")?;
        Ok(ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            if let Ok(d) = driver() {
                unsafe {
                    bind_ctx_raw(d, self.ctx);
                    let _ = (d.cuEventDestroy_v2)(self.raw);
                }
            }
        }
    }
}

pub struct CudaGraphExec {
    pub raw: CUgraphExec,
    pub ctx: CUcontext,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    pub fn launch(&self, stream: &CudaStream) -> Result<(), String> {
        let d = driver()?;
        check(unsafe { (d.cuGraphLaunch)(self.raw, stream.raw) }, "cuGraphLaunch")
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            if let Ok(d) = driver() {
                unsafe {
                    bind_ctx_raw(d, self.ctx);
                    let _ = (d.cuGraphExecDestroy)(self.raw);
                }
            }
        }
    }
}

pub struct DeviceBuf {
    pub ptr: CUdeviceptr,
    pub bytes: usize,
    pub ctx: CUcontext,
}

unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

impl DeviceBuf {
    pub fn alloc(bytes: usize) -> Result<Self, String> {
        let bytes = bytes.max(16);
        let d = driver()?;
        let ctx = current_ctx()?;
        let mut ptr: CUdeviceptr = 0;
        check(unsafe { (d.cuMemAlloc_v2)(&mut ptr, bytes) }, "cuMemAlloc")?;
        Ok(Self { ptr, bytes, ctx })
    }

    pub fn alloc_zeroed(bytes: usize, stream: &CudaStream) -> Result<Self, String> {
        let buf = Self::alloc(bytes)?;
        buf.zero_async(stream)?;
        Ok(buf)
    }

    pub fn zero_async(&self, stream: &CudaStream) -> Result<(), String> {
        let d = driver()?;
        check(unsafe { (d.cuMemsetD8Async)(self.ptr, 0, self.bytes, stream.raw) }, "cuMemsetD8Async")
    }

    pub fn zero_u32_sync(&self) -> Result<(), String> {
        let d = driver()?;
        check(unsafe { (d.cuMemsetD32_v2)(self.ptr, 0, 1) }, "cuMemsetD32_v2")
    }

    pub fn copy_from_host<T>(&self, data: &[T]) -> Result<(), String> {
        let n = std::mem::size_of_val(data);
        if n > self.bytes {
            return Err(format!("HtoD overflow: {n} > {}", self.bytes));
        }
        let d = driver()?;
        check(unsafe { (d.cuMemcpyHtoD_v2)(self.ptr, data.as_ptr() as *const c_void, n) }, "cuMemcpyHtoD")
    }

    pub fn copy_from_host_async<T>(&self, data: &[T], stream: &CudaStream) -> Result<(), String> {
        let n = std::mem::size_of_val(data);
        if n > self.bytes {
            return Err(format!("HtoDAsync overflow: {n} > {}", self.bytes));
        }
        let d = driver()?;
        check(
            unsafe { (d.cuMemcpyHtoDAsync_v2)(self.ptr, data.as_ptr() as *const c_void, n, stream.raw) },
            "cuMemcpyHtoDAsync",
        )
    }

    pub fn copy_to_host<T>(&self, out: &mut [T]) -> Result<(), String> {
        let n = std::mem::size_of_val(out);
        if n > self.bytes {
            return Err(format!("DtoH overflow: {n} > {}", self.bytes));
        }
        let d = driver()?;
        check(unsafe { (d.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, self.ptr, n) }, "cuMemcpyDtoH")
    }

    pub fn copy_to_host_async<T>(&self, out: &mut [T], stream: &CudaStream) -> Result<(), String> {
        let n = std::mem::size_of_val(out);
        if n > self.bytes {
            return Err(format!("DtoHAsync overflow: {n} > {}", self.bytes));
        }
        let d = driver()?;
        check(
            unsafe { (d.cuMemcpyDtoHAsync_v2)(out.as_mut_ptr() as *mut c_void, self.ptr, n, stream.raw) },
            "cuMemcpyDtoHAsync",
        )
    }

    #[inline]
    pub fn copy_dtod_async(dst: CUdeviceptr, src: CUdeviceptr, bytes: usize, stream: &CudaStream) -> Result<(), String> {
        let d = driver()?;
        check(
            unsafe { (d.cuMemcpyDtoDAsync_v2)(dst, src, bytes, stream.raw) },
            "cuMemcpyDtoDAsync",
        )
    }

    pub fn slice_ptr(&self, byte_offset: usize) -> CUdeviceptr {
        self.ptr + byte_offset as u64
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            if let Ok(d) = driver() {
                unsafe {
                    bind_ctx_raw(d, self.ctx);
                    let _ = (d.cuMemFree_v2)(self.ptr);
                }
            }
        }
    }
}

pub struct PinnedBuf<T> {
    pub host_ptr: *mut T,
    pub dev_ptr: CUdeviceptr,
    pub len: usize,
    pub ctx: CUcontext,
    _marker: PhantomData<T>,
}

unsafe impl<T: Send> Send for PinnedBuf<T> {}
unsafe impl<T: Sync> Sync for PinnedBuf<T> {}

impl<T> PinnedBuf<T> {
    pub fn alloc(len: usize) -> Result<Self, String> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| "PinnedBuf size overflow".to_string())?
            .max(16);
        let d = driver()?;
        let ctx = current_ctx()?;
        let mut p: *mut c_void = ptr::null_mut();
        check(
            unsafe { (d.cuMemHostAlloc)(&mut p, bytes, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP) },
            "cuMemHostAlloc",
        )?;
        let mut dev_ptr: CUdeviceptr = 0;
        if let Err(e) = check(unsafe { (d.cuMemHostGetDevicePointer_v2)(&mut dev_ptr, p, 0) }, "cuMemHostGetDevicePointer") {
            unsafe {
                let _ = (d.cuMemFreeHost)(p);
            }
            return Err(e);
        }
        Ok(Self {
            host_ptr: p as *mut T,
            dev_ptr,
            len,
            ctx,
            _marker: PhantomData,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.host_ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.len) }
    }
}

impl<T> Drop for PinnedBuf<T> {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            if let Ok(d) = driver() {
                unsafe {
                    bind_ctx_raw(d, self.ctx);
                    let _ = (d.cuMemFreeHost)(self.host_ptr as *mut c_void);
                }
            }
        }
    }
}

pub struct CudaModule {
    pub raw: CUmodule,
    pub ctx: CUcontext,
}

unsafe impl Send for CudaModule {}
unsafe impl Sync for CudaModule {}

impl CudaModule {
    pub fn load_cubin(cubin: &[u8]) -> Result<Self, String> {
        let d = driver()?;
        let ctx = current_ctx()?;
        let mut m: CUmodule = ptr::null_mut();
        check(unsafe { (d.cuModuleLoadData)(&mut m, cubin.as_ptr() as *const c_void) }, "cuModuleLoadData")?;
        Ok(Self { raw: m, ctx })
    }

    pub fn load_file(path: &str) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        Self::load_cubin(&bytes)
    }

    pub fn get_function(&self, name: &str) -> Result<CudaFunc, String> {
        let d = driver()?;
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        let mut f: CUfunction = ptr::null_mut();
        check(unsafe { (d.cuModuleGetFunction)(&mut f, self.raw, cname.as_ptr()) }, &format!("cuModuleGetFunction({name})"))?;
        Ok(CudaFunc { raw: f })
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            if let Ok(d) = driver() {
                unsafe {
                    bind_ctx_raw(d, self.ctx);
                    let _ = (d.cuModuleUnload)(self.raw);
                }
            }
        }
    }
}

#[derive(Copy, Clone)]
pub struct CudaFunc {
    pub raw: CUfunction,
}

unsafe impl Send for CudaFunc {}
unsafe impl Sync for CudaFunc {}

impl CudaFunc {
    pub fn set_max_dynamic_smem(&self, bytes: i32) -> Result<(), String> {
        let d = driver()?;
        check(
            unsafe { (d.cuFuncSetAttribute)(self.raw, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes) },
            "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
        )
    }

    pub fn set_preferred_smem_carveout(&self, pct: i32) -> Result<(), String> {
        let d = driver()?;
        check(
            unsafe { (d.cuFuncSetAttribute)(self.raw, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, pct) },
            "cuFuncSetAttribute(PREFERRED_SHARED_MEMORY_CARVEOUT)",
        )
    }

    #[inline]
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        stream: &CudaStream,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let d = driver()?;
        check(
            unsafe {
                (d.cuLaunchKernel)(
                    self.raw,
                    grid.0, grid.1, grid.2,
                    block.0, block.1, block.2,
                    smem_bytes,
                    stream.raw,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_driver_p2p_and_poc_cubin() {
        let c0 = CudaContext::retain_primary(0).expect("ctx0");
        let c1 = CudaContext::retain_primary(1).expect("ctx1");
        let p01 = c0.enable_peer(&c1).expect("p2p 0->1");
        let p10 = c1.enable_peer(&c0).expect("p2p 1->0");
        let (f0, t0) = c0.mem_info().expect("mem0");
        let (f1, t1) = c1.mem_info().expect("mem1");
        println!(
            "GPU0 free={:.1}/{:.1} MiB, GPU1 free={:.1}/{:.1} MiB, P2P=({},{})",
            f0 as f64 / 1048576.0, t0 as f64 / 1048576.0,
            f1 as f64 / 1048576.0, t1 as f64 / 1048576.0,
            p01, p10
        );
        assert!(p01 && p10, "TP=2 P2P must be enabled between GPU 0 and GPU 1");
    }
}
