import importlib.abc
import os
import sys


def _is_mesa():
    if os.environ.get("LIBGL_ALWAYS_SOFTWARE") == "1":
        return True
    preset = os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES", "").strip()
    if preset:
        parts = [p for p in preset.split(os.pathsep) if p]
        if parts and all("mesa" in os.path.basename(p).lower() for p in parts):
            return True
    return False


def _wrap_egl_context(module):
    orig = getattr(module, "create_initialized_egl_device_display", None)
    if orig is None or getattr(orig, "_mesa_wrapped", False):
        return

    def _safe_create(device_id=0):
        if not _is_mesa():
            return orig(device_id=device_id)
        egl = getattr(module, "EGL", None)
        err_mod = getattr(module, "error", None)
        gl_err = getattr(err_mod, "GLError", Exception) if err_mod is not None else Exception
        os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
        try:
            disp = orig(device_id=0)
            if egl is None or disp != egl.EGL_NO_DISPLAY:
                return disp
        except Exception:
            if egl is None:
                raise
        all_devices = egl.eglQueryDevicesEXT()
        for dev in all_devices:
            disp = egl.eglGetPlatformDisplayEXT(egl.EGL_PLATFORM_DEVICE_EXT, dev, None)
            if disp != egl.EGL_NO_DISPLAY and egl.eglGetError() == egl.EGL_SUCCESS:
                try:
                    ok = egl.eglInitialize(disp, None, None)
                except gl_err:
                    continue
                if ok == egl.EGL_TRUE and egl.eglGetError() == egl.EGL_SUCCESS:
                    return disp
        return egl.EGL_NO_DISPLAY

    _safe_create._mesa_wrapped = True
    module.create_initialized_egl_device_display = _safe_create


class _MesaLoader(importlib.abc.Loader):
    def __init__(self, inner, target):
        self._inner = inner
        self._target = target

    def create_module(self, spec):
        if hasattr(self._inner, "create_module"):
            return self._inner.create_module(spec)
        return None

    def exec_module(self, module):
        if self._target == "robosuite.utils.binding_utils" and _is_mesa():
            os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
            try:
                self._inner.exec_module(module)
            finally:
                os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
            return
        self._inner.exec_module(module)
        if self._target == "robosuite.renderers.context.egl_context":
            _wrap_egl_context(module)


class _MesaFinder(importlib.abc.MetaPathFinder):
    TARGETS = frozenset(("robosuite.utils.binding_utils", "robosuite.renderers.context.egl_context"))

    def __init__(self):
        self._busy = set()

    def find_spec(self, fullname, path, target=None):
        if fullname not in self.TARGETS or fullname in self._busy or not _is_mesa():
            return None
        self._busy.add(fullname)
        try:
            for finder in list(sys.meta_path):
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _MesaLoader(spec.loader, fullname)
                    return spec
            return None
        finally:
            self._busy.discard(fullname)


def install():
    if not _is_mesa():
        return
    if not any(isinstance(f, _MesaFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _MesaFinder())
    mod = sys.modules.get("robosuite.renderers.context.egl_context")
    if mod is not None:
        _wrap_egl_context(mod)


install()
