"""Select local T1 and lesion files in a browser, then open a prepared workbench."""

import argparse
import asyncio
from contextlib import suppress
from html import escape
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic
from uuid import uuid4
from webbrowser import open as open_browser

from aiohttp import web

from ecoloc.backend.import_service import (
    CASE_ID, attach_vascular_to_case, build_imported_manifest, case_has_vascular,
    case_has_ventricles, check_hd_bet_weights, delete_case_directory, extract_cli_args,
    list_saved_case_manifests, match_volume_suffix, read_case_metadata, read_log_tail,
    sanitize_case_label, validate_volumes, write_case_manifest,
)
from ecoloc.backend.pipeline_service import PipelineService


WORKBENCH_URL = re.compile(r" - Local:\s+(http://127\.0\.0\.1:\d+/)")
SAFE_CASE_KEY = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


async def receive_files(request, stage):
    if request.content_type != "multipart/form-data":
        raise ValueError("请选择本机影像文件。")
    files = {}
    label = ""
    upload = await request.multipart()
    async for part in upload:
        kind = getattr(part, "name", None)
        if kind == "label":
            raw = (await part.read(decode=True)).decode("utf-8", errors="replace")
            label = sanitize_case_label(raw)
            continue
        if kind not in ("t1", "tumor", "vascular") or kind in files:
            raise ValueError("请分别选择一份 T1 和可选的肿瘤掩膜、血管影像。")
        if not part.filename and kind in ("tumor", "vascular"):
            continue
        suffix = match_volume_suffix(part.filename)
        if suffix is None:
            raise ValueError("请选择 NIfTI、MGZ 或 MGH 格式的影像。")
        path = stage / f"{kind}{suffix}"
        with path.open("wb") as target:
            while chunk := await part.read_chunk(256 * 1024):
                target.write(chunk)
        if not path.stat().st_size:
            raise ValueError("所选影像文件为空。")
        files[kind] = path
    if "t1" not in files:
        raise ValueError("请选择三维 T1 影像。")
    return files, label


async def receive_vascular_file(request, stage):
    if request.content_type != "multipart/form-data":
        raise ValueError("请选择本机血管影像文件。")
    upload = await request.multipart()
    staged = None
    async for part in upload:
        if getattr(part, "name", None) != "vascular" or staged is not None:
            raise ValueError("请选择单个血管影像文件。")
        if not part.filename:
            continue
        suffix = match_volume_suffix(part.filename)
        if suffix is None:
            raise ValueError("请选择 NIfTI、MGZ 或 MGH 格式的影像。")
        path = stage / f"vascular{suffix}"
        with path.open("wb") as target:
            while chunk := await part.read_chunk(256 * 1024):
                target.write(chunk)
        if not path.stat().st_size:
            raise ValueError("所选影像文件为空。")
        staged = path
    if staged is None:
        raise ValueError("请选择血管影像文件。")
    return staged


class CaseImporter:
    def __init__(self, root, weights, threads, port, pipeline=None):
        self.root = root
        self.weights = weights
        self.threads = threads
        self.origin = f"http://127.0.0.1:{port}"
        self.allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
        self.import_lock = asyncio.Lock()
        self.workbench_lock = asyncio.Lock()
        self.children = set()
        self.workbenches = {}
        self.active_job = None
        self.import_task = None
        self._pipeline = pipeline

    @property
    def pipeline(self):
        if self._pipeline is None:
            self._pipeline = PipelineService(self.root, weights=self.weights, threads=self.threads)
        return self._pipeline

    @pipeline.setter
    def pipeline(self, value):
        self._pipeline = value

    def cleanup_stale_temps(self):
        if not self.root.is_dir():
            return
        for entry in self.root.iterdir():
            if entry.is_dir() and entry.name.startswith((".import-", ".vascular-upload-")):
                with suppress(OSError):
                    delete_case_directory(entry)

    async def spawn(self, module, args, log_file):
        with log_file.open("wb") as log:
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-u", "-m", module, *map(str, args),
                stdout=log, stderr=asyncio.subprocess.STDOUT,
            )
        self.children.add(process)
        return process

    async def stop(self, process):
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
        await process.wait()
        self.children.discard(process)

    async def shutdown(self, _app):
        if self.import_task is not None and not self.import_task.done():
            if self.active_job is not None:
                self.active_job["cancelled"] = True
            self.import_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.import_task
        await asyncio.gather(*(self.stop(process) for process in tuple(self.children)))
        if self._pipeline is not None:
            with suppress(Exception):
                await asyncio.to_thread(self._pipeline.close)
            self._pipeline = None

    def _case_summary(self, manifest_path: Path, case_id_override: str | None = None, label_override: str | None = None):
        case_id, label, has_tumor, mtime = read_case_metadata(manifest_path)
        if case_id_override:
            case_id = case_id_override
        if label_override:
            label = label_override
        folder = manifest_path.parent
        has_vascular = (
            case_has_vascular(manifest_path)
            or (folder / "vascular" / "manifest.json").is_file()
        )
        has_ventricles = case_has_ventricles(manifest_path)
        has_mni = (folder / "mni_1mm").is_dir()
        has_placement = (folder / "placement" / "project.json").is_file()
        entry = self.workbenches.get(case_id)
        running = entry is not None and entry[0].returncode is None
        return case_id, label, has_tumor, has_vascular, has_ventricles, has_mni, has_placement, running, mtime

    async def _list_external_cases(self):
        if self._pipeline is None and not (self.root / ".pipeline" / "jobs.sqlite3").is_file():
            return []
        try:
            return await asyncio.to_thread(self.pipeline.list_cases)
        except Exception:
            return []

    async def _find_registered_case(self, case_id: str):
        for item in await self._list_external_cases():
            if item.get("id") == case_id:
                return item
        return None

    async def _render_module_page(self, module: str):
        rows = []
        local_manifests = list_saved_case_manifests(self.root)
        local_paths = {path.resolve() for path in local_manifests}
        for path in local_manifests:
            case_id, label, has_tumor, has_vascular, has_ventricles, has_mni, has_placement, running, mtime = self._case_summary(path)
            title = escape(label) if label else f"病例 {case_id}"
            badges = []
            if has_tumor:
                badges.append('<span class="badge">含肿瘤掩膜</span>')
            if has_vascular:
                badges.append('<span class="badge badge-vasc">含血管模态</span>')
            if has_ventricles:
                badges.append('<span class="badge badge-vent">含脑室</span>')
            if has_mni:
                badges.append('<span class="badge">含 MNI</span>')
            if has_placement:
                badges.append('<span class="badge">含定位记录</span>')
            if running:
                badges.append('<span class="badge badge-live">运行中</span>')
            vasc_label = "更换血管" if has_vascular else "补充血管"
            vent_btn = (
                ""
                if has_ventricles else
                f'<button class="quiet" type="button" data-action="ventricles" data-id="{escape(case_id)}">补建脑室</button>'
            )
            stop_btn = (
                f'<button class="quiet" type="button" data-action="stop" data-id="{escape(case_id)}">停止</button>'
                if running else ""
            )
            rows.append(
                '<li class="case-row">'
                '<div class="case-info">'
                f'<strong>{title}</strong>'
                f'<span class="case-meta mono">{escape(case_id)} · {mtime}</span>'
                f'<span class="case-badges">{"".join(badges)}</span>'
                '</div>'
                '<div class="case-actions">'
                f'<form class="case-open-form" action="/open/{escape(case_id)}" method="post">'
                '<button class="quiet case-open" type="submit">进入电极定位</button></form>'
                f'<button class="quiet" type="button" data-action="vascular" data-id="{escape(case_id)}">{vasc_label}</button>'
                f'{vent_btn}'
                f'{stop_btn}'
                f'<button class="quiet case-danger" type="button" data-action="delete" data-id="{escape(case_id)}">删除</button>'
                '</div></li>'
            )
        for item in await self._list_external_cases():
            reg_id = str(item.get("id") or "").strip()
            raw_path = str(item.get("manifest_path") or "").strip()
            if not reg_id or not raw_path:
                continue
            mpath = Path(raw_path)
            try:
                resolved = mpath.resolve()
            except OSError:
                resolved = mpath
            if resolved in local_paths:
                continue
            if mpath.is_file():
                case_id, label, has_tumor, has_vascular, has_ventricles, has_mni, has_placement, running, mtime = self._case_summary(
                    mpath, case_id_override=reg_id, label_override=str(item.get("label") or "").strip(),
                )
                has_placement = has_placement or (
                    self.root / ".external-workbenches" / case_id / "placement" / "project.json"
                ).is_file()
            else:
                case_id = reg_id
                label = str(item.get("label") or "").strip()
                has_tumor = has_vascular = has_ventricles = has_mni = has_placement = running = False
                mtime = "清单路径不可读"
            title = escape(label) if label else f"病例 {escape(case_id)}"
            badges = ['<span class="badge">外部登记</span>']
            if has_tumor:
                badges.append('<span class="badge">含肿瘤掩膜</span>')
            if has_vascular:
                badges.append('<span class="badge badge-vasc">含血管模态</span>')
            if has_ventricles:
                badges.append('<span class="badge badge-vent">含脑室</span>')
            if has_mni:
                badges.append('<span class="badge">含 MNI</span>')
            if has_placement:
                badges.append('<span class="badge">含定位记录</span>')
            if running:
                badges.append('<span class="badge badge-live">运行中</span>')
            vent_btn = (
                f'<button class="quiet" type="button" data-action="ventricles" data-id="{escape(case_id)}">补建脑室</button>'
                if (mpath.is_file() and not has_ventricles) else ""
            )
            stop_btn = (
                f'<button class="quiet" type="button" data-action="stop" data-id="{escape(case_id)}">停止</button>'
                if running else ""
            )
            rows.append(
                '<li class="case-row">'
                '<div class="case-info">'
                f'<strong>{title}</strong>'
                f'<span class="case-meta mono">{escape(case_id)} · {mtime} · {escape(str(mpath))}</span>'
                f'<span class="case-badges">{"".join(badges)}</span>'
                '</div>'
                '<div class="case-actions">'
                f'<form class="case-open-form" action="/open/{escape(case_id)}" method="post">'
                '<button class="quiet case-open" type="submit">进入电极定位</button></form>'
                f'{vent_btn}'
                f'{stop_btn}'
                f'<button class="quiet case-danger" type="button" data-action="unregister" data-id="{escape(case_id)}" data-label="{title}">移出列表</button>'
                '</div></li>'
            )
        is_localize = module == "localize"
        template = Path(__file__).with_name("import_case.html").read_text(encoding="utf-8")
        empty = '<li class="case-empty">暂无可用病例。可在下方登记现有 case.json，或前往「影像预处理」生成病例包。</li>'
        for key, value in (
            ("{{page_title}}", "ECoLoc · 电极定位" if is_localize else "ECoLoc · 影像预处理"),
            ("{{active_module}}", "localize" if is_localize else "preprocess"),
            ("{{nav_preprocess_class}}", "module-tab" if is_localize else "module-tab active"),
            ("{{nav_preprocess_current}}", "" if is_localize else ' aria-current="page"'),
            ("{{nav_localize_class}}", "module-tab active" if is_localize else "module-tab"),
            ("{{nav_localize_current}}", ' aria-current="page"' if is_localize else ""),
            ("{{preprocess_hidden}}", " hidden" if is_localize else ""),
            ("{{localize_hidden}}", "" if is_localize else " hidden"),
            ("{{saved_cases_count}}", str(len(rows))),
            ("{{saved_cases}}", "".join(rows) or empty),
        ):
            template = template.replace(key, value)
        return web.Response(
            text=template,
            content_type="text/html",
            headers={"Cache-Control": "no-store"},
        )

    async def page(self, _request):
        return await self._render_module_page("preprocess")

    async def preprocess_page(self, _request):
        return await self._render_module_page("preprocess")

    async def localize_page(self, _request):
        return await self._render_module_page("localize")

    def check_origin(self, request):
        origin = request.headers.get("Origin")
        if origin not in self.allowed_origins:
            raise web.HTTPForbidden(text="请从 ECoLoc 本机导入页面提交文件。")

    async def status(self, _request):
        job = self.active_job
        if not job:
            return web.json_response({
                "busy": False, "job_id": "", "state": "idle", "stage": "",
                "elapsed_s": 0.0, "log_tail": "", "url": None, "error": None,
            })
        ended = job.get("finished")
        elapsed = (ended if ended is not None else monotonic()) - job["started"]
        return web.json_response({
            "busy": job["state"] == "running",
            "job_id": job["job_id"],
            "state": job["state"],
            "stage": job["stage"],
            "elapsed_s": round(max(0.0, elapsed), 1),
            "log_tail": read_log_tail(job.get("log_path")),
            "url": job.get("url"),
            "error": job.get("error"),
        })

    async def cancel_import(self, request):
        self.check_origin(request)
        job = self.active_job
        if not job or job.get("state") != "running":
            return web.json_response({"cancelled": False})
        job["cancelled"] = True
        process = job.get("process")
        if process is not None and process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
        return web.json_response({"cancelled": True})

    async def import_case(self, request):
        self.check_origin(request)
        if self.import_lock.locked() or (self.active_job and self.active_job.get("state") == "running"):
            return web.json_response({"error": "正在处理另一例，完成后可继续导入。"}, status=409)
        async with self.import_lock:
            if self.active_job and self.active_job.get("state") == "running":
                return web.json_response({"error": "正在处理另一例，完成后可继续导入。"}, status=409)
            case_id = uuid4().hex[:12]
            job = {
                "job_id": case_id,
                "case_id": case_id,
                "state": "running",
                "started": monotonic(),
                "finished": None,
                "stage": "正在接收并校验本机影像…",
                "log_path": None,
                "process": None,
                "cancelled": False,
                "url": None,
                "error": None,
            }
            self.active_job = job
            temp_dir = Path(mkdtemp(prefix=".import-", dir=self.root))
            stage = temp_dir / "case"
            try:
                check_hd_bet_weights(self.weights)
                stage.mkdir()
                files, label = await receive_files(request, stage)
                if job["cancelled"]:
                    raise ValueError("已取消本次导入。")
                await asyncio.to_thread(validate_volumes, files["t1"], files.get("tumor"), files.get("vascular"))
                if job["cancelled"]:
                    raise ValueError("已取消本次导入。")
            except (ValueError, OSError) as exc:
                with suppress(OSError):
                    delete_case_directory(temp_dir)
                message = str(exc) if isinstance(exc, ValueError) else "无法读取或保存病例文件。请检查本机存储。"
                job["state"] = "cancelled" if job["cancelled"] else "error"
                job["error"] = message
                job["finished"] = monotonic()
                return web.json_response({"error": message}, status=400)
            job["stage"] = "正在运行 HD-BET 生成脑掩膜与包络面…"
            job["log_path"] = stage / "extraction.log"
            self.import_task = asyncio.create_task(self._run_import_job(job, temp_dir, stage, files, label))
            return web.json_response({"job_id": case_id, "status": "running"}, status=202)

    async def _run_import_job(self, job, temp_dir, stage, files, label):
        case_id = job["case_id"]
        try:
            log_path = stage / "extraction.log"
            module, args = extract_cli_args(files["t1"], self.weights, stage / "envelope", self.threads)
            process = await self.spawn(module, args, log_path)
            job["process"] = process
            try:
                rc = await process.wait()
                if job["cancelled"]:
                    raise ValueError("已取消本次导入。")
                if rc:
                    raise ValueError("包络面生成失败。请检查 T1 是否为完整三维影像，以及 HD-BET 环境和本机内存。")
            finally:
                await self.stop(process)
            tumor_name = files["tumor"].name if "tumor" in files else None
            vascular_name = files["vascular"].name if "vascular" in files else None
            manifest = build_imported_manifest(
                files["t1"].name, tumor_name=tumor_name, label=label, vascular_name=vascular_name,
            )
            write_case_manifest(stage, manifest)
            stage.rename(self.root / case_id)
            job["stage"] = "正在启动三维摆位工作台…"
            url, err = await self._start_workbench(case_id)
            if err is not None:
                raise ValueError(err)
            job["url"] = url
            job["stage"] = "导入完成，正在打开工作台…"
            job["state"] = "done"
        except asyncio.CancelledError:
            job["state"] = "cancelled"
            job["error"] = "已取消本次导入。"
            raise
        except (ValueError, OSError) as exc:
            message = str(exc) if isinstance(exc, ValueError) else "无法读取或保存病例文件。请检查本机存储。"
            job["state"] = "cancelled" if job["cancelled"] else "error"
            job["error"] = message
        finally:
            job["finished"] = monotonic()
            with suppress(OSError):
                if temp_dir.exists():
                    delete_case_directory(temp_dir)
            self.import_task = None

    async def upload_vascular(self, request):
        self.check_origin(request)
        case_id = request.match_info["case_id"]
        folder = self.root / case_id
        if not CASE_ID.fullmatch(case_id) or not (folder / "case.json").is_file():
            raise web.HTTPNotFound()
        try:
            with TemporaryDirectory(prefix=".vascular-upload-", dir=self.root) as temp:
                staged = await receive_vascular_file(request, Path(temp))
                await asyncio.to_thread(attach_vascular_to_case, folder, staged, staged.name)
                filename = staged.name
        except (ValueError, OSError) as exc:
            message = str(exc) if isinstance(exc, ValueError) else "无法保存血管影像。请检查文件与本机存储。"
            return web.json_response({"error": message}, status=400)
        async with self.workbench_lock:
            entry = self.workbenches.pop(case_id, None)
            if entry is not None:
                await self.stop(entry[0])
        return web.json_response({"updated": True, "filename": filename})

    async def generate_ventricles(self, request):
        self.check_origin(request)
        case_id = request.match_info["case_id"]
        manifest_path = None
        if CASE_ID.fullmatch(case_id) and (self.root / case_id / "case.json").is_file():
            manifest_path = self.root / case_id / "case.json"
        elif SAFE_CASE_KEY.fullmatch(case_id):
            registered = await self._find_registered_case(case_id)
            if registered is not None:
                candidate = Path(registered["manifest_path"])
                if candidate.is_file():
                    manifest_path = candidate
        if manifest_path is None:
            raise web.HTTPNotFound()
        async with self.workbench_lock:
            entry = self.workbenches.pop(case_id, None)
            if entry is not None:
                await self.stop(entry[0])
        try:
            result = await asyncio.to_thread(self.pipeline.generate_case_ventricles, manifest_path)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({"updated": True, **result})

    async def reopen_case(self, request):
        self.check_origin(request)
        case_id = request.match_info["case_id"]
        if CASE_ID.fullmatch(case_id) and (self.root / case_id / "case.json").is_file():
            return await self.open_case(case_id)
        if SAFE_CASE_KEY.fullmatch(case_id):
            registered = await self._find_registered_case(case_id)
            if registered is not None:
                manifest_path = Path(registered["manifest_path"])
                if manifest_path.is_file():
                    return await self.open_case(case_id, manifest_path=manifest_path)
        raise web.HTTPNotFound()

    async def stop_case(self, request):
        self.check_origin(request)
        case_id = request.match_info["case_id"]
        if not (CASE_ID.fullmatch(case_id) or SAFE_CASE_KEY.fullmatch(case_id)):
            raise web.HTTPNotFound()
        async with self.workbench_lock:
            entry = self.workbenches.pop(case_id, None)
            if entry is not None:
                await self.stop(entry[0])
                return web.json_response({"stopped": True})
        return web.json_response({"stopped": False})

    async def delete_case(self, request):
        self.check_origin(request)
        case_id = request.match_info["case_id"]
        registered = await self._find_registered_case(case_id)
        if registered is not None:
            reg_manifest = Path(registered["manifest_path"]).resolve()
            local_manifest = (self.root / case_id / "case.json").resolve()
            if reg_manifest != local_manifest:
                return web.json_response(
                    {"error": "外部登记病例仅引用原目录，禁止通过删除接口删除外部原始病例目录。"},
                    status=400,
                )
        folder = self.root / case_id
        if not CASE_ID.fullmatch(case_id) or not folder.is_dir():
            raise web.HTTPNotFound()
        async with self.workbench_lock:
            entry = self.workbenches.pop(case_id, None)
            if entry is not None:
                await self.stop(entry[0])
        await asyncio.to_thread(delete_case_directory, folder)
        return web.json_response({"deleted": True})

    async def unregister_case(self, request):
        self.check_origin(request)
        case_id = request.match_info["case_id"]
        if not SAFE_CASE_KEY.fullmatch(case_id):
            raise web.HTTPNotFound()
        async with self.workbench_lock:
            entry = self.workbenches.pop(case_id, None)
            if entry is not None:
                await self.stop(entry[0])
        try:
            result = await asyncio.to_thread(self.pipeline.unregister_case, case_id)
        except (ValueError, KeyError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(result)

    async def _start_workbench(self, case_id, manifest_path: Path | None = None):
        async with self.workbench_lock:
            entry = self.workbenches.get(case_id)
            if entry is not None:
                process, url = entry
                if process.returncode is None:
                    return url, None
                await self.stop(process)
                self.workbenches.pop(case_id)
            if manifest_path is None:
                folder = self.root / case_id
                manifest_path = folder / "case.json"
                workspace_dir = folder / "placement"
                log = folder / "workbench.log"
            else:
                manifest_path = Path(manifest_path).resolve()
                folder = manifest_path.parent
                if folder.parent == self.root.resolve():
                    workspace_dir = folder / "placement"
                    log = folder / "workbench.log"
                else:
                    ext_dir = self.root / ".external-workbenches" / case_id
                    ext_dir.mkdir(parents=True, exist_ok=True)
                    workspace_dir = (folder / "placement") if (folder / "placement").is_dir() else (ext_dir / "placement")
                    log = ext_dir / "workbench.log"
            try:
                process = await self.spawn("ecoloc.frontend.app", [
                    "--case-manifest", manifest_path,
                    "--workspace", workspace_dir, "--port", 0, "--no-browser",
                    "--import-home", f"{self.origin}/localize",
                ], log)
            except OSError:
                return None, "无法启动摆位工作台。"
            try:
                async with asyncio.timeout(60):
                    while process.returncode is None:
                        if match := WORKBENCH_URL.search(log.read_text(encoding="utf-8", errors="replace")):
                            url = match.group(1)
                            self.workbenches[case_id] = process, url
                            return url, None
                        await asyncio.sleep(.2)
            except TimeoutError:
                pass
            finally:
                if case_id not in self.workbenches:
                    await self.stop(process)
            return None, f"病例 {case_id} 已保存。工作台启动失败，可在「电极定位」页从病例列表重试。"

    async def open_case(self, case_id, manifest_path: Path | None = None):
        if manifest_path is None:
            url, error = await self._start_workbench(case_id)
        else:
            url, error = await self._start_workbench(case_id, manifest_path)
        if url is not None:
            return web.json_response({"url": url})
        return web.json_response({"error": error}, status=500)

    @staticmethod
    async def _read_json(request):
        try:
            payload = await request.json()
        except Exception as exc:
            raise ValueError("请求体须为有效的 JSON 对象。") from exc
        if not isinstance(payload, dict):
            raise ValueError("请求体须为 JSON 对象。")
        return payload

    async def pipeline_capabilities(self, _request):
        try:
            data = await asyncio.to_thread(self.pipeline.capabilities)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(data)

    async def pipeline_get_runtime_config(self, _request):
        try:
            data = await asyncio.to_thread(self.pipeline.get_runtime_config)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(data)

    async def pipeline_update_runtime_config(self, request):
        self.check_origin(request)
        try:
            payload = await self._read_json(request)
            data = await asyncio.to_thread(self.pipeline.update_runtime_config, payload)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(data)

    async def pipeline_list_models(self, request):
        refresh = request.query.get("refresh", "").strip().lower() in ("1", "true", "yes")
        try:
            data = await asyncio.to_thread(self.pipeline.list_models, refresh=refresh)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(data)

    async def pipeline_download_models(self, request):
        self.check_origin(request)
        try:
            raw = (await request.text()).strip() if request.can_read_body else ""
            payload = json.loads(raw) if raw else {}
            if not isinstance(payload, dict):
                raise ValueError("请求体必须是 JSON 对象。")
            model_ids = payload.get("model_ids")
            include_optional = bool(payload.get("include_optional", False))
            data = await asyncio.to_thread(
                self.pipeline.start_model_download, model_ids, include_optional=include_optional,
            )
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(data)

    async def pipeline_cancel_models(self, request):
        self.check_origin(request)
        try:
            data = await asyncio.to_thread(self.pipeline.cancel_model_download)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(data)

    async def pipeline_import_model(self, request):
        self.check_origin(request)
        model_id = request.match_info["model_id"]
        try:
            payload = await self._read_json(request)
            source_path = payload.get("source_path") if "source_path" in payload else payload.get("path", "")
            data = await asyncio.to_thread(self.pipeline.import_local_model, model_id, source_path)
        except (ValueError, KeyError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(data)

    async def pipeline_inventory(self, request):
        self.check_origin(request)
        try:
            payload = await self._read_json(request)
            path = payload.get("path") if "path" in payload else payload.get("input_path", "")
            data = await asyncio.to_thread(self.pipeline.inventory, path)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(data)

    async def pipeline_batch_inventory(self, request):
        self.check_origin(request)
        try:
            payload = await self._read_json(request)
            path = payload.get("path") if "path" in payload else payload.get("root_path", "")
            data = await asyncio.to_thread(self.pipeline.batch_inventory, path)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(data)

    async def pipeline_wildcard_inventory(self, request):
        self.check_origin(request)
        try:
            payload = await self._read_json(request)
            data = await asyncio.to_thread(self.pipeline.wildcard_inventory, payload)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(data)

    async def pipeline_list_jobs(self, _request):
        try:
            jobs = await asyncio.to_thread(self.pipeline.list_jobs)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({"jobs": jobs})

    async def pipeline_submit_job(self, request):
        self.check_origin(request)
        try:
            config = await self._read_json(request)
            job = await asyncio.to_thread(self.pipeline.submit, config)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(job)

    async def pipeline_submit_batch(self, request):
        self.check_origin(request)
        try:
            payload = await self._read_json(request)
            result = await asyncio.to_thread(self.pipeline.submit_batch, payload)
        except (ValueError, OSError) as exc:
            body = {"error": str(exc)}
            if hasattr(exc, "errors"):
                body["errors"] = exc.errors
            return web.json_response(body, status=400)
        return web.json_response(result)

    async def pipeline_get_job(self, request):
        job_id = request.match_info["job_id"]
        try:
            job = await asyncio.to_thread(self.pipeline.get_job, job_id)
        except (ValueError, KeyError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=404)
        return web.json_response(job)

    async def pipeline_cancel_job(self, request):
        self.check_origin(request)
        job_id = request.match_info["job_id"]
        try:
            job = await asyncio.to_thread(self.pipeline.cancel, job_id)
        except (ValueError, KeyError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(job)

    async def pipeline_retry_job(self, request):
        self.check_origin(request)
        job_id = request.match_info["job_id"]
        try:
            job = await asyncio.to_thread(self.pipeline.retry, job_id)
        except (ValueError, KeyError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(job)

    async def pipeline_delete_job(self, request):
        self.check_origin(request)
        job_id = request.match_info["job_id"]
        try:
            result = await asyncio.to_thread(self.pipeline.delete_job, job_id)
        except (ValueError, KeyError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(result)

    async def pipeline_resume_job(self, request):
        self.check_origin(request)
        job_id = request.match_info["job_id"]
        try:
            job = await asyncio.to_thread(self.pipeline.resume_stage2, job_id)
        except (ValueError, KeyError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(job)

    async def pipeline_cancel_batch(self, request):
        self.check_origin(request)
        batch_id = request.match_info["batch_id"]
        try:
            result = await asyncio.to_thread(self.pipeline.cancel_batch, batch_id)
        except (ValueError, KeyError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(result)

    async def pipeline_retry_batch(self, request):
        self.check_origin(request)
        batch_id = request.match_info["batch_id"]
        try:
            result = await asyncio.to_thread(self.pipeline.retry_batch, batch_id)
        except (ValueError, KeyError, OSError) as exc:
            body = {"error": str(exc)}
            if hasattr(exc, "errors"):
                body["errors"] = exc.errors
            return web.json_response(body, status=400)
        return web.json_response(result)

    async def pipeline_delete_batch(self, request):
        self.check_origin(request)
        batch_id = request.match_info["batch_id"]
        try:
            result = await asyncio.to_thread(self.pipeline.delete_batch, batch_id)
        except (ValueError, KeyError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(result)

    async def pipeline_resume_batch(self, request):
        self.check_origin(request)
        batch_id = request.match_info["batch_id"]
        try:
            result = await asyncio.to_thread(self.pipeline.resume_batch_stage2, batch_id)
        except (ValueError, KeyError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(result)

    async def pipeline_register_case(self, request):
        self.check_origin(request)
        try:
            payload = await self._read_json(request)
            manifest_path = payload.get("manifest_path") or payload.get("path") or ""
            record = await asyncio.to_thread(self.pipeline.register_case, manifest_path)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        result = dict(record)
        if payload.get("open"):
            url, error = await self._start_workbench(result["id"], Path(result["manifest_path"]))
            if url is not None:
                result["url"] = url
            elif error is not None:
                result["open_error"] = error
        return web.json_response(result)


def create_app(importer: CaseImporter):
    app = web.Application(client_max_size=2 * 1024 ** 3)
    app.router.add_get("/", importer.page)
    app.router.add_get("/preprocess", importer.preprocess_page)
    app.router.add_get("/localize", importer.localize_page)
    app.router.add_get("/status", importer.status)
    app.router.add_post("/import", importer.import_case)
    app.router.add_post("/cancel", importer.cancel_import)
    app.router.add_post("/open/{case_id}", importer.reopen_case)
    app.router.add_post("/vascular/{case_id}", importer.upload_vascular)
    app.router.add_post("/ventricles/{case_id}", importer.generate_ventricles)
    app.router.add_post("/stop/{case_id}", importer.stop_case)
    app.router.add_post("/delete/{case_id}", importer.delete_case)
    app.router.add_post("/unregister/{case_id}", importer.unregister_case)
    app.router.add_get("/api/pipeline/capabilities", importer.pipeline_capabilities)
    app.router.add_get("/api/pipeline/runtime-config", importer.pipeline_get_runtime_config)
    app.router.add_post("/api/pipeline/runtime-config", importer.pipeline_update_runtime_config)
    app.router.add_get("/api/pipeline/models", importer.pipeline_list_models)
    app.router.add_post("/api/pipeline/models/download", importer.pipeline_download_models)
    app.router.add_post("/api/pipeline/models/cancel", importer.pipeline_cancel_models)
    app.router.add_post("/api/pipeline/models/{model_id}/import", importer.pipeline_import_model)
    app.router.add_post("/api/pipeline/inventory", importer.pipeline_inventory)
    app.router.add_post("/api/pipeline/batch-inventory", importer.pipeline_batch_inventory)
    app.router.add_post("/api/pipeline/wildcard-inventory", importer.pipeline_wildcard_inventory)
    app.router.add_get("/api/pipeline/jobs", importer.pipeline_list_jobs)
    app.router.add_post("/api/pipeline/jobs", importer.pipeline_submit_job)
    app.router.add_post("/api/pipeline/batch-jobs", importer.pipeline_submit_batch)
    app.router.add_get("/api/pipeline/jobs/{job_id}", importer.pipeline_get_job)
    app.router.add_post("/api/pipeline/jobs/{job_id}/cancel", importer.pipeline_cancel_job)
    app.router.add_post("/api/pipeline/jobs/{job_id}/retry", importer.pipeline_retry_job)
    app.router.add_post("/api/pipeline/jobs/{job_id}/delete", importer.pipeline_delete_job)
    app.router.add_post("/api/pipeline/jobs/{job_id}/resume", importer.pipeline_resume_job)
    app.router.add_post("/api/pipeline/batches/{batch_id}/cancel", importer.pipeline_cancel_batch)
    app.router.add_post("/api/pipeline/batches/{batch_id}/retry", importer.pipeline_retry_batch)
    app.router.add_post("/api/pipeline/batches/{batch_id}/delete", importer.pipeline_delete_batch)
    app.router.add_post("/api/pipeline/batches/{batch_id}/resume", importer.pipeline_resume_batch)
    app.router.add_post("/api/pipeline/register-case", importer.pipeline_register_case)

    async def styles(_request):
        return web.FileResponse(Path(__file__).with_name("workbench.css"))

    app.router.add_get("/style.css", styles)
    app.on_shutdown.append(importer.shutdown)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(".ecoloc/imports"))
    parser.add_argument("--weights", type=Path, default=Path(".ecoloc/models/hd-bet"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.threads <= 32 or not 1 <= args.port <= 65535:
        parser.error("线程数须在 1–32，端口须在 1–65535")
    importer = CaseImporter(args.workspace.resolve(), args.weights.resolve(), args.threads, args.port)
    importer.root.mkdir(parents=True, exist_ok=True)
    importer.cleanup_stale_temps()
    app = create_app(importer)
    if not args.no_browser:
        async def show_page(_app):
            asyncio.get_running_loop().call_later(.5, open_browser, f"{importer.origin}/preprocess")
        app.on_startup.append(show_page)
    web.run_app(app, host="127.0.0.1", port=args.port, access_log=None)


if __name__ == "__main__":
    main()
