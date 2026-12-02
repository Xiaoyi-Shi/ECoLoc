"""Declarative Trame UI views for the ECoLoc localization workbench."""

from pathlib import Path

from trame.ui.html import DivLayout
from trame.widgets import client, html, vtk

from .scene import CAMERA_PRESETS


def build_ui(wb):
    wb.server.controller.trigger("ecoloc_browse_slice")(wb.browse_slice)
    wb.server.controller.trigger("ecoloc_step_slice")(wb.step_slice_cursor)
    wb.server.controller.trigger("ecoloc_reset_slice")(wb.show_slices)
    wb.server.controller.trigger("ecoloc_gizmo_move")(wb.gizmo_move_array)
    wb.server.controller.trigger("ecoloc_gizmo_rotate")(wb.gizmo_rotate_array)
    wb.server.controller.trigger("ecoloc_gizmo_key")(wb.gizmo_key_nudge)
    wb.server.controller.trigger("ecoloc_array_action")(wb.handle_array_action)
    with DivLayout(wb.server):
        client.Style(Path(__file__).with_name("workbench.css").read_text(encoding="utf-8"))
        client.ClientStateChange(
            value="save_state",
            change="window.__ecolocDirty = ($event === '有未保存修改');",
        )
        client.ClientStateChange(
            value="selected",
            change=(
                "requestAnimationFrame(() => {"
                "  const chip = document.getElementById('contact-' + $event);"
                "  const scroller = chip && chip.closest('.contact-scroll');"
                "  if (!chip || !scroller) return;"
                "  const cRect = chip.getBoundingClientRect();"
                "  const sRect = scroller.getBoundingClientRect();"
                "  if (cRect.top < sRect.top) scroller.scrollTop -= (sRect.top - cRect.top + 6);"
                "  else if (cRect.bottom > sRect.bottom) scroller.scrollTop += (cRect.bottom - sRect.bottom + 6);"
                "  if (cRect.left < sRect.left) scroller.scrollLeft -= (sRect.left - cRect.left + 6);"
                "  else if (cRect.right > sRect.right) scroller.scrollLeft += (cRect.right - sRect.right + 6);"
                "});"
            ),
        )
        client.ClientStateChange(
            value="slice_images",
            change="window.__ecolocScheduleSliceSync?.();",
        )
        client.ClientStateChange(
            value="active_tab",
            change="if ($event === 'slices') window.__ecolocScheduleSliceSync?.();",
        )
        client.Script(
            "window.__ecolocGetCamera = (view) => {"
            "  try { return view && view.getCamera ? view.getCamera() : null; }"
            "  catch (_) { return null; }"
            "};"
            "window.addEventListener('beforeunload', (e) => {"
            "  if (window.__ecolocDirty) { e.preventDefault(); e.returnValue = ''; }"
            "});"
            "(() => {"
            "  let activeObserver = null;"
            "  const syncSceneParamSpace = () => {"
            "    const row = document.querySelector('.scene-param-row');"
            "    if (!row) return;"
            "    const openDetails = row.querySelector('details.scene-param-group[open]');"
            "    const body = openDetails && openDetails.querySelector('.scene-drawer-body');"
            "    if (!body || window.matchMedia('(max-width: 720px)').matches) {"
            "      row.style.setProperty('--open-drawer-space', '0px');"
            "      return;"
            "    }"
            "    row.style.setProperty('--open-drawer-space', (body.offsetHeight + 6) + 'px');"
            "  };"
            "  const rebindSceneParamObserver = () => {"
            "    if (activeObserver) { activeObserver.disconnect(); activeObserver = null; }"
            "    const body = document.querySelector('.scene-param-row details.scene-param-group[open] > .scene-drawer-body');"
            "    if (body && typeof ResizeObserver !== 'undefined') {"
            "      activeObserver = new ResizeObserver(() => syncSceneParamSpace());"
            "      activeObserver.observe(body);"
            "    }"
            "    syncSceneParamSpace();"
            "  };"
            "  document.addEventListener('toggle', (e) => {"
            "    const el = e.target;"
            "    if (el && el.matches && el.matches('details.scene-param-group')) {"
            "      if (el.open) {"
            "        document.querySelectorAll('details.scene-param-group[open]').forEach((d) => {"
            "          if (d !== el) d.removeAttribute('open');"
            "        });"
            "      }"
            "      rebindSceneParamObserver();"
            "      requestAnimationFrame(rebindSceneParamObserver);"
            "    }"
            "  }, true);"
            "  window.addEventListener('resize', syncSceneParamSpace);"
            "})();"
            "document.addEventListener('click', (e) => {"
            "  document.querySelectorAll('details.inline-popover[open]').forEach((d) => {"
            "    if (!d.contains(e.target)) d.removeAttribute('open');"
            "  });"
            "  if (e.target && e.target.closest && e.target.closest('#toolbar-slice-verify')) {"
            "    requestAnimationFrame(() => {"
            "      const el = document.getElementById('bottom-tools-panel');"
            "      if (el && el.scrollIntoView) el.scrollIntoView({ behavior: 'smooth', block: 'nearest' });"
            "    });"
            "  }"
            "});"
            "document.addEventListener('keydown', (e) => {"
            "  if (e.key === 'Escape') {"
            "    document.querySelectorAll('details.inline-popover[open], details.scene-param-group[open]').forEach((d) => {"
            "      d.removeAttribute('open');"
            "    });"
            "  }"
            "});"
            "(() => {"
            "  const MIN_SLICE_SEND_MS = 32;"
            "  let nextClientSeq = 0;"
            "  let rafId = null;"
            "  let rafTarget = null;"
            "  let localOverride = null;"
            "  const observedViewports = typeof WeakSet !== 'undefined' ? new WeakSet() : null;"
            "  let sliceResizeObserver = null;"
            "  const drag = {"
            "    active: false, pointerId: null, plane: '', space: '', epoch: 0,"
            "    el: null, trigger: null, natW: 0, natH: 0,"
            "    lastSentAt: 0, lastSentUV: null, lastSentSeq: 0,"
            "    pendingUV: null, pendingSeq: 0, timerId: null,"
            "  };"
            "  window.__ecolocSliceImageRect = (img, fallbackW = 0, fallbackH = 0) => {"
            "    if (!img || !img.getBoundingClientRect) return null;"
            "    const rect = img.getBoundingClientRect();"
            "    if (!(rect.width > 0 && rect.height > 0)) return null;"
            "    const natW = img.naturalWidth || fallbackW || 0;"
            "    const natH = img.naturalHeight || fallbackH || 0;"
            "    if (!(natW > 0 && natH > 0)) {"
            "      return { left: rect.left, top: rect.top, width: rect.width, height: rect.height };"
            "    }"
            "    const scale = Math.min(rect.width / natW, rect.height / natH);"
            "    const drawW = natW * scale;"
            "    const drawH = natH * scale;"
            "    return {"
            "      left: rect.left + (rect.width - drawW) * 0.5,"
            "      top: rect.top + (rect.height - drawH) * 0.5,"
            "      width: drawW,"
            "      height: drawH,"
            "    };"
            "  };"
            "  window.__ecolocSliceLocalBox = (vp, fallbackW = 0, fallbackH = 0) => {"
            "    if (!vp || !vp.getBoundingClientRect) return null;"
            "    const img = vp.querySelector ? vp.querySelector('img') : null;"
            "    const imgBox = window.__ecolocSliceImageRect(img, fallbackW, fallbackH);"
            "    const vpRect = vp.getBoundingClientRect();"
            "    if (!imgBox || !vpRect || !(vpRect.width > 0 && vpRect.height > 0)) return null;"
            "    return {"
            "      left: imgBox.left - vpRect.left - (vp.clientLeft || 0),"
            "      top: imgBox.top - vpRect.top - (vp.clientTop || 0),"
            "      width: imgBox.width,"
            "      height: imgBox.height,"
            "    };"
            "  };"
            "  window.__ecolocSliceImageUV = (img, clientX, clientY, clampOutside = false, fallbackW = 0, fallbackH = 0) => {"
            "    const box = window.__ecolocSliceImageRect(img, fallbackW, fallbackH);"
            "    if (!box || !(box.width > 0 && box.height > 0)) return null;"
            "    const rawU = (clientX - box.left) / box.width;"
            "    const rawV = (clientY - box.top) / box.height;"
            "    if (!clampOutside && (rawU < 0 || rawU > 1 || rawV < 0 || rawV > 1)) return null;"
            "    return [Math.min(1, Math.max(0, rawU)), Math.min(1, Math.max(0, rawV))];"
            "  };"
            "  const ensureViewportObserved = (vp) => {"
            "    if (!vp || !observedViewports || observedViewports.has(vp)) return;"
            "    if (typeof ResizeObserver === 'undefined') return;"
            "    if (!sliceResizeObserver) {"
            "      sliceResizeObserver = new ResizeObserver((entries) => {"
            "        for (const entry of entries) window.__ecolocSyncSliceViewport(entry.target);"
            "      });"
            "    }"
            "    observedViewports.add(vp);"
            "    sliceResizeObserver.observe(vp);"
            "  };"
            "  const resolveCrosshairUV = (vp) => {"
            "    const ds = (vp && vp.dataset) || {};"
            "    const plane = ds.slicePlane || '';"
            "    const space = ds.sliceSpace || '';"
            "    const epoch = Number(ds.sliceEpoch || 0);"
            "    const ackSeq = Number(ds.sliceClientSeq || 0);"
            "    if (localOverride && localOverride.plane === plane) {"
            "      if (localOverride.epoch !== epoch || localOverride.space !== space || ackSeq >= localOverride.seq) {"
            "        localOverride = null;"
            "      } else {"
            "        return [localOverride.u, localOverride.v];"
            "      }"
            "    }"
            "    const serverU = Number(ds.sliceU);"
            "    const serverV = Number(ds.sliceV);"
            "    if (!Number.isFinite(serverU) || !Number.isFinite(serverV)) return null;"
            "    return [Math.min(1, Math.max(0, serverU)), Math.min(1, Math.max(0, serverV))];"
            "  };"
            "  window.__ecolocSyncSliceViewport = (vp) => {"
            "    if (!vp || !vp.querySelector) return;"
            "    ensureViewportObserved(vp);"
            "    const boxEl = vp.querySelector('.slice-image-box');"
            "    const crossEl = vp.querySelector('.slice-crosshair');"
            "    if (!boxEl || !crossEl) return;"
            "    const fallbackW = (drag.active && drag.el === vp) ? drag.natW : 0;"
            "    const fallbackH = (drag.active && drag.el === vp) ? drag.natH : 0;"
            "    const box = window.__ecolocSliceLocalBox(vp, fallbackW, fallbackH);"
            "    const uv = resolveCrosshairUV(vp);"
            "    if (!box || !uv || !(box.width > 0 && box.height > 0)) {"
            "      boxEl.style.width = '0px';"
            "      boxEl.style.height = '0px';"
            "      return;"
            "    }"
            "    boxEl.style.left = box.left + 'px';"
            "    boxEl.style.top = box.top + 'px';"
            "    boxEl.style.width = box.width + 'px';"
            "    boxEl.style.height = box.height + 'px';"
            "    crossEl.style.left = (uv[0] * 100) + '%';"
            "    crossEl.style.top = (uv[1] * 100) + '%';"
            "  };"
            "  window.__ecolocSyncAllSliceViewports = () => {"
            "    document.querySelectorAll('.slice-viewport').forEach((vp) => {"
            "      window.__ecolocSyncSliceViewport(vp);"
            "    });"
            "  };"
            "  window.__ecolocOnSliceImageLoad = (e) => {"
            "    const img = e && e.currentTarget;"
            "    const vp = img && img.closest ? img.closest('.slice-viewport') : null;"
            "    if (vp) window.__ecolocSyncSliceViewport(vp);"
            "  };"
            "  const scheduleCrosshairRAF = (vp) => {"
            "    if (rafId !== null) {"
            "      if (rafTarget !== vp) rafTarget = null;"
            "      return;"
            "    }"
            "    rafTarget = vp;"
            "    rafId = window.requestAnimationFrame(() => {"
            "      rafId = null;"
            "      const target = rafTarget;"
            "      rafTarget = null;"
            "      if (target) window.__ecolocSyncSliceViewport(target);"
            "      else window.__ecolocSyncAllSliceViewports();"
            "    });"
            "  };"
            "  window.__ecolocScheduleSliceSync = () => scheduleCrosshairRAF(null);"
            "  const sendUV = (plane, uv, space, triggerFn, seq) => {"
            "    if (!triggerFn || !uv) return;"
            "    drag.lastSentAt = performance.now();"
            "    drag.lastSentUV = uv;"
            "    drag.lastSentSeq = seq;"
            "    triggerFn('ecoloc_browse_slice', [plane, uv[0], uv[1], space, seq]);"
            "  };"
            "  const flushPending = () => {"
            "    drag.timerId = null;"
            "    if (!drag.active || !drag.pendingUV) return;"
            "    const uv = drag.pendingUV;"
            "    const seq = drag.pendingSeq;"
            "    drag.pendingUV = null;"
            "    drag.pendingSeq = 0;"
            "    sendUV(drag.plane, uv, drag.space, drag.trigger, seq);"
            "  };"
            "  const clearDrag = (reconcileUnsent = false) => {"
            "    if (drag.timerId !== null) { clearTimeout(drag.timerId); drag.timerId = null; }"
            "    const prevEl = drag.el;"
            "    if (prevEl && prevEl.classList) prevEl.classList.remove('is-dragging');"
            "    if (reconcileUnsent && localOverride && localOverride.plane === drag.plane) {"
            "      if (drag.lastSentSeq > 0 && drag.lastSentUV) {"
            "        localOverride.u = drag.lastSentUV[0];"
            "        localOverride.v = drag.lastSentUV[1];"
            "        localOverride.seq = drag.lastSentSeq;"
            "      } else {"
            "        localOverride = null;"
            "      }"
            "    }"
            "    drag.active = false; drag.pointerId = null; drag.plane = ''; drag.space = ''; drag.epoch = 0;"
            "    drag.el = null; drag.trigger = null; drag.natW = 0; drag.natH = 0;"
            "    drag.lastSentUV = null; drag.lastSentSeq = 0;"
            "    drag.pendingUV = null; drag.pendingSeq = 0;"
            "    if (reconcileUnsent) scheduleCrosshairRAF(prevEl);"
            "  };"
            "  window.__ecolocSlicePointerDown = (e, plane, space, triggerFn) => {"
            "    if (!e || e.isPrimary === false) return;"
            "    if (e.pointerType === 'mouse' && e.button !== 0) return;"
            "    const el = e.currentTarget;"
            "    const img = el && el.querySelector ? el.querySelector('img') : null;"
            "    const uv = window.__ecolocSliceImageUV(img, e.clientX, e.clientY, false);"
            "    if (!uv) return;"
            "    e.preventDefault();"
            "    if (el.focus) { try { el.focus({ preventScroll: true }); } catch (_) { el.focus(); } }"
            "    const switchedPlane = Boolean(localOverride && localOverride.plane !== plane);"
            "    clearDrag(false);"
            "    const epoch = Number((el.dataset && el.dataset.sliceEpoch) || 0);"
            "    nextClientSeq = Math.max(nextClientSeq, Number(el.dataset.sliceClientSeq || 0));"
            "    const seq = ++nextClientSeq;"
            "    drag.active = true; drag.pointerId = e.pointerId; drag.plane = plane; drag.space = space;"
            "    drag.epoch = epoch; drag.el = el; drag.trigger = triggerFn;"
            "    drag.natW = (img && img.naturalWidth) || 0;"
            "    drag.natH = (img && img.naturalHeight) || 0;"
            "    localOverride = { plane, space, epoch, seq, u: uv[0], v: uv[1] };"
            "    if (el.classList) el.classList.add('is-dragging');"
            "    if (el.setPointerCapture) { try { el.setPointerCapture(e.pointerId); } catch (_) {} }"
            "    scheduleCrosshairRAF(switchedPlane ? null : el);"
            "    sendUV(plane, uv, space, triggerFn, seq);"
            "  };"
            "  window.__ecolocSlicePointerMove = (e, plane, space, triggerFn) => {"
            "    if (!drag.active || !e || e.pointerId !== drag.pointerId || drag.plane !== plane) return;"
            "    e.preventDefault();"
            "    const el = e.currentTarget || drag.el;"
            "    const curEpoch = Number((el && el.dataset && el.dataset.sliceEpoch) || 0);"
            "    const curSpace = (el && el.dataset && el.dataset.sliceSpace) || space;"
            "    if (curEpoch !== drag.epoch || curSpace !== drag.space) {"
            "      clearDrag(true);"
            "      return;"
            "    }"
            "    const img = el && el.querySelector ? el.querySelector('img') : null;"
            "    const uv = window.__ecolocSliceImageUV(img, e.clientX, e.clientY, true, drag.natW, drag.natH);"
            "    if (!uv) return;"
            "    if (localOverride && localOverride.plane === plane"
            "        && Math.abs(uv[0] - localOverride.u) < 1e-5"
            "        && Math.abs(uv[1] - localOverride.v) < 1e-5) return;"
            "    const seq = ++nextClientSeq;"
            "    localOverride = { plane, space: drag.space, epoch: drag.epoch, seq, u: uv[0], v: uv[1] };"
            "    scheduleCrosshairRAF(el);"
            "    drag.pendingUV = uv; drag.pendingSeq = seq; drag.trigger = triggerFn;"
            "    const elapsed = performance.now() - drag.lastSentAt;"
            "    if (elapsed >= MIN_SLICE_SEND_MS && drag.timerId === null) {"
            "      flushPending();"
            "    } else if (drag.timerId === null) {"
            "      drag.timerId = window.setTimeout(flushPending, Math.max(12, MIN_SLICE_SEND_MS - elapsed));"
            "    }"
            "  };"
            "  window.__ecolocSlicePointerEnd = (e, plane, space, triggerFn, commitFinal) => {"
            "    if (!drag.active) return;"
            "    if (e && e.pointerId !== undefined && e.pointerId !== drag.pointerId) return;"
            "    if (drag.timerId !== null) { clearTimeout(drag.timerId); drag.timerId = null; }"
            "    const el = (e && e.currentTarget) || drag.el;"
            "    if (commitFinal && e) {"
            "      const img = el && el.querySelector ? el.querySelector('img') : null;"
            "      const finalUV = window.__ecolocSliceImageUV("
            "        img, e.clientX, e.clientY, true, drag.natW, drag.natH,"
            "      ) || drag.pendingUV;"
            "      if (finalUV && (!drag.lastSentUV"
            "          || Math.abs(finalUV[0] - drag.lastSentUV[0]) > 1e-5"
            "          || Math.abs(finalUV[1] - drag.lastSentUV[1]) > 1e-5)) {"
            "        const seq = ++nextClientSeq;"
            "        localOverride = { plane: drag.plane, space: drag.space, epoch: drag.epoch, seq, u: finalUV[0], v: finalUV[1] };"
            "        scheduleCrosshairRAF(el);"
            "        sendUV(drag.plane || plane, finalUV, drag.space || space, triggerFn || drag.trigger, seq);"
            "      } else if (localOverride && localOverride.plane === drag.plane && drag.lastSentSeq > 0 && drag.lastSentUV) {"
            "        localOverride.u = drag.lastSentUV[0];"
            "        localOverride.v = drag.lastSentUV[1];"
            "        localOverride.seq = drag.lastSentSeq;"
            "        scheduleCrosshairRAF(el);"
            "      }"
            "    }"
            "    if (el && el.releasePointerCapture && e && e.pointerId !== undefined) {"
            "      try {"
            "        if (!el.hasPointerCapture || el.hasPointerCapture(e.pointerId)) {"
            "          el.releasePointerCapture(e.pointerId);"
            "        }"
            "      } catch (_) {}"
            "    }"
            "    clearDrag(!commitFinal);"
            "  };"
            "  window.__ecolocSliceKeyDown = (e, plane, space, triggerFn) => {"
            "    if (!e || !triggerFn) return;"
            "    const step = e.shiftKey ? 5 : 1;"
            "    if (e.key === 'ArrowLeft') { e.preventDefault(); triggerFn('ecoloc_step_slice', [plane, -step, 0, space]); }"
            "    else if (e.key === 'ArrowRight') { e.preventDefault(); triggerFn('ecoloc_step_slice', [plane, step, 0, space]); }"
            "    else if (e.key === 'ArrowUp') { e.preventDefault(); triggerFn('ecoloc_step_slice', [plane, 0, -step, space]); }"
            "    else if (e.key === 'ArrowDown') { e.preventDefault(); triggerFn('ecoloc_step_slice', [plane, 0, step, space]); }"
            "    else if (e.key === 'Home' || e.key === '0') { e.preventDefault(); triggerFn('ecoloc_reset_slice', []); }"
            "  };"
            "  window.addEventListener('resize', () => scheduleCrosshairRAF(null));"
            "  window.addEventListener('blur', () => clearDrag(true));"
            "})();"
            "(() => {"
            "  const MIN_GIZMO_MS = 32;"
            "  const HIT_RADIUS_PX = 28;"
            "  const RING_TOLERANCE_PX = 14;"
            "  const vSub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];"
            "  const vAdd = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];"
            "  const vScale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];"
            "  const vDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];"
            "  const vCross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];"
            "  const vNorm = (a) => Math.hypot(a[0], a[1], a[2]);"
            "  const vUnit = (a) => { const n = vNorm(a); return n > 1e-8 ? [a[0] / n, a[1] / n, a[2] / n] : [0, 0, 1]; };"
            "  const stageRect = (el) => {"
            "    const canvas = el && el.querySelector ? (el.querySelector('canvas') || el) : el;"
            "    return canvas && canvas.getBoundingClientRect ? canvas.getBoundingClientRect() : null;"
            "  };"
            "  const camBasis = (cam) => {"
            "    if (!cam || !cam.position || !cam.focalPoint || !cam.viewUp) return null;"
            "    const fwd = vUnit(vSub(cam.focalPoint, cam.position));"
            "    const right = vUnit(vCross(fwd, cam.viewUp));"
            "    const up = vUnit(vCross(right, fwd));"
            "    return { pos: cam.position, fwd, right, up, parallel: Boolean(cam.parallelProjection),"
            "             scale: Number(cam.parallelScale || 65), angle: Number(cam.viewAngle || 30) };"
            "  };"
            "  const worldToCanvas = (pt, basis, rect) => {"
            "    if (!pt || !basis || !rect || !(rect.width > 0 && rect.height > 0)) return null;"
            "    const rel = vSub(pt, basis.pos);"
            "    const z = vDot(rel, basis.fwd);"
            "    const x = vDot(rel, basis.right);"
            "    const y = vDot(rel, basis.up);"
            "    const aspect = rect.width / rect.height;"
            "    let halfH = basis.scale;"
            "    if (!basis.parallel) {"
            "      if (z <= 1e-3) return null;"
            "      halfH = z * Math.tan((basis.angle * Math.PI) / 360);"
            "    }"
            "    const halfW = halfH * aspect;"
            "    if (!(halfH > 1e-6 && halfW > 1e-6)) return null;"
            "    const ndcX = x / halfW;"
            "    const ndcY = y / halfH;"
            "    return [(ndcX * 0.5 + 0.5) * rect.width, (0.5 - ndcY * 0.5) * rect.height];"
            "  };"
            "  const canvasToRay = (cx, cy, basis, rect) => {"
            "    if (!basis || !rect || !(rect.width > 0 && rect.height > 0)) return null;"
            "    const aspect = rect.width / rect.height;"
            "    const ndcX = (cx / rect.width) * 2 - 1;"
            "    const ndcY = 1 - (cy / rect.height) * 2;"
            "    if (basis.parallel) {"
            "      const halfH = basis.scale;"
            "      const halfW = halfH * aspect;"
            "      const origin = vAdd(vAdd(basis.pos, vScale(basis.right, ndcX * halfW)), vScale(basis.up, ndcY * halfH));"
            "      return { origin, dir: basis.fwd };"
            "    }"
            "    const halfH = Math.tan((basis.angle * Math.PI) / 360);"
            "    const halfW = halfH * aspect;"
            "    const dir = vUnit(vAdd(vAdd(basis.fwd, vScale(basis.right, ndcX * halfW)), vScale(basis.up, ndcY * halfH)));"
            "    return { origin: basis.pos, dir };"
            "  };"
            "  const rayPlaneAngle = (ray, gizmo) => {"
            "    if (!ray || !gizmo || !gizmo.center_mm || !gizmo.normal_mm) return null;"
            "    const denom = vDot(ray.dir, gizmo.normal_mm);"
            "    if (Math.abs(denom) < 1e-5) return null;"
            "    const t = vDot(vSub(gizmo.center_mm, ray.origin), gizmo.normal_mm) / denom;"
            "    const hit = vAdd(ray.origin, vScale(ray.dir, t));"
            "    const rel = vSub(hit, gizmo.center_mm);"
            "    const u = vDot(rel, gizmo.row_dir_mm);"
            "    const v = vDot(rel, gizmo.col_dir_mm);"
            "    if (Math.hypot(u, v) < 1e-3) return null;"
            "    return Math.atan2(v, u) * (180 / Math.PI);"
            "  };"
            "  const gizmoState = {"
            "    mode: '', pointerId: null, el: null, view: null, gizmo: null, trigger: null,"
            "    startAngle: 0, lastRay: null, lastDelta: 0, endedAt: 0,"
            "    inFlight: false, pending: null, finalCommit: null,"
            "  };"
            "  const setHudText = (text) => {"
            "    const el = document.getElementById('gizmo-drag-hud');"
            "    if (!el) return;"
            "    if (text) { el.classList.add('is-visible'); el.textContent = text; }"
            "    else { el.classList.remove('is-visible'); el.textContent = ''; }"
            "  };"
            "  const pumpGizmoQueue = () => {"
            "    if (gizmoState.inFlight) return;"
            "    let job = null;"
            "    if (gizmoState.finalCommit) {"
            "      job = gizmoState.finalCommit;"
            "      gizmoState.finalCommit = null;"
            "      gizmoState.pending = null;"
            "    } else if (gizmoState.pending) {"
            "      job = gizmoState.pending;"
            "      gizmoState.pending = null;"
            "    }"
            "    if (!job || !job.trigger) return;"
            "    gizmoState.inFlight = true;"
            "    let res;"
            "    try {"
            "      res = job.trigger(job.name, job.args);"
            "    } catch (_) {"
            "      gizmoState.inFlight = false;"
            "      return;"
            "    }"
            "    Promise.resolve(res).finally(() => {"
            "      gizmoState.inFlight = false;"
            "      if (gizmoState.pending || gizmoState.finalCommit) {"
            "        requestAnimationFrame(pumpGizmoQueue);"
            "      }"
            "    });"
            "  };"
            "  const distPointSeg = (px, py, ax, ay, bx, by) => {"
            "    const dx = bx - ax, dy = by - ay;"
            "    const lenSq = dx * dx + dy * dy;"
            "    if (lenSq < 1e-6) return Math.hypot(px - ax, py - ay);"
            "    const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / lenSq));"
            "    return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));"
            "  };"
            "  const hitGizmo = (e, view, gizmo) => {"
            "    if (!gizmo || !gizmo.array_id || !view) return '';"
            "    if (e.target && e.target.closest && e.target.closest('button, select, input, label, .scene-camera-dock')) return '';"
            "    if (e.altKey) return 'move';"
            "    if (e.shiftKey) return 'rotate';"
            "    const cam = window.__ecolocGetCamera(view);"
            "    const basis = camBasis(cam);"
            "    const rect = stageRect(e.currentTarget);"
            "    if (!basis || !rect || !(rect.width > 0 && rect.height > 0)) return '';"
            "    const cx = e.clientX - rect.left;"
            "    const cy = e.clientY - rect.top;"
            "    const m2 = worldToCanvas(gizmo.move_handle_mm, basis, rect);"
            "    const dm = m2 ? Math.hypot(cx - m2[0], cy - m2[1]) : 1e9;"
            "    if (dm <= HIT_RADIUS_PX) return 'move';"
            "    let dRing = 1e9;"
            "    const ringPts = Array.isArray(gizmo.ring_points_mm) ? gizmo.ring_points_mm : [];"
            "    if (ringPts.length >= 4) {"
            "      const proj = ringPts.map((pt) => worldToCanvas(pt, basis, rect));"
            "      for (let i = 0; i < proj.length; i++) {"
            "        const a = proj[i], b = proj[(i + 1) % proj.length];"
            "        if (a && b) dRing = Math.min(dRing, distPointSeg(cx, cy, a[0], a[1], b[0], b[1]));"
            "      }"
            "    } else {"
            "      const c2 = worldToCanvas(gizmo.center_mm, basis, rect);"
            "      const r2 = worldToCanvas(gizmo.rotate_handle_mm, basis, rect);"
            "      if (c2 && r2) {"
            "        const ringR = Math.hypot(r2[0] - c2[0], r2[1] - c2[1]);"
            "        dRing = Math.abs(Math.hypot(cx - c2[0], cy - c2[1]) - ringR);"
            "      }"
            "    }"
            "    if (dRing <= RING_TOLERANCE_PX + 2) return 'rotate';"
            "    return '';"
            "  };"
            "  window.__ecolocGizmoSuppressClick = (e) => {"
            "    if (performance.now() - gizmoState.endedAt < 180) {"
            "      e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();"
            "    }"
            "  };"
            "  window.__ecolocGizmoPointerDown = (e, view, gizmo, triggerFn) => {"
            "    if (!e || e.button !== 0 || !gizmo || !gizmo.array_id || !triggerFn) return;"
            "    const hit = hitGizmo(e, view, gizmo);"
            "    if (!hit) return;"
            "    e.preventDefault();"
            "    e.stopPropagation();"
            "    e.stopImmediatePropagation();"
            "    const el = e.currentTarget;"
            "    const cam = window.__ecolocGetCamera(view);"
            "    const basis = camBasis(cam);"
            "    const rect = stageRect(el);"
            "    const ray = canvasToRay(e.clientX - rect.left, e.clientY - rect.top, basis, rect);"
            "    if (!ray) return;"
            "    gizmoState.mode = hit;"
            "    gizmoState.pointerId = e.pointerId;"
            "    gizmoState.el = el;"
            "    gizmoState.view = view;"
            "    gizmoState.gizmo = JSON.parse(JSON.stringify(gizmo));"
            "    gizmoState.trigger = triggerFn;"
            "    gizmoState.pending = null;"
            "    gizmoState.finalCommit = null;"
            "    gizmoState.lastRay = ray;"
            "    gizmoState.lastDelta = 0;"
            "    gizmoState.startAngle = hit === 'rotate' ? (rayPlaneAngle(ray, gizmo) || 0) : 0;"
            "    if (el.setPointerCapture) { try { el.setPointerCapture(e.pointerId); } catch (_) {} }"
            "    el.classList.add('is-gizmo-dragging');"
            "    setHudText(hit === 'move' ? '移动电极中（松手精准贴合）' : '旋转 0.0°');"
            "  };"
            "  window.__ecolocGizmoPointerMove = (e, view, gizmo, triggerFn) => {"
            "    const el = e && e.currentTarget;"
            "    if (!el) return;"
            "    if (!gizmoState.mode) {"
            "      const hit = hitGizmo(e, view, gizmo);"
            "      el.dataset.gizmoHover = hit || '';"
            "      return;"
            "    }"
            "    if (e.pointerId !== gizmoState.pointerId) return;"
            "    e.preventDefault();"
            "    e.stopPropagation();"
            "    e.stopImmediatePropagation();"
            "    const cam = window.__ecolocGetCamera(gizmoState.view || view);"
            "    const basis = camBasis(cam);"
            "    const rect = stageRect(el);"
            "    const ray = canvasToRay(e.clientX - rect.left, e.clientY - rect.top, basis, rect);"
            "    if (!ray) return;"
            "    gizmoState.lastRay = ray;"
            "    if (gizmoState.mode === 'rotate') {"
            "      const ang = rayPlaneAngle(ray, gizmoState.gizmo);"
            "      if (ang === null) return;"
            "      let delta = ang - gizmoState.startAngle;"
            "      while (delta > 180) delta -= 360;"
            "      while (delta < -180) delta += 360;"
            "      gizmoState.lastDelta = delta;"
            "      setHudText(`旋转 ${delta >= 0 ? '+' : ''}${delta.toFixed(1)}°`);"
            "      gizmoState.pending = {"
            "        trigger: gizmoState.trigger,"
            "        name: 'ecoloc_gizmo_rotate',"
            "        args: [gizmoState.gizmo.array_id, delta, true],"
            "      };"
            "      pumpGizmoQueue();"
            "    } else if (gizmoState.mode === 'move') {"
            "      gizmoState.pending = {"
            "        trigger: gizmoState.trigger,"
            "        name: 'ecoloc_gizmo_move',"
            "        args: [gizmoState.gizmo.array_id, ray.origin, ray.dir, true],"
            "      };"
            "      pumpGizmoQueue();"
            "    }"
            "  };"
            "  window.__ecolocGizmoPointerEnd = (e, commit) => {"
            "    if (!gizmoState.mode) return;"
            "    if (e && gizmoState.pointerId !== null && e.pointerId !== gizmoState.pointerId) return;"
            "    if (e) { e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation(); }"
            "    const { mode, el, gizmo, trigger, lastRay, lastDelta, pointerId } = gizmoState;"
            "    gizmoState.mode = ''; gizmoState.pointerId = null; gizmoState.el = null;"
            "    gizmoState.view = null; gizmoState.gizmo = null; gizmoState.trigger = null;"
            "    gizmoState.pending = null;"
            "    gizmoState.endedAt = performance.now();"
            "    if (el) {"
            "      el.classList.remove('is-gizmo-dragging');"
            "      el.dataset.gizmoHover = '';"
            "      if (pointerId !== null && el.releasePointerCapture) {"
            "        try { if (el.hasPointerCapture(pointerId)) el.releasePointerCapture(pointerId); } catch (_) {}"
            "      }"
            "    }"
            "    setHudText('');"
            "    if (!trigger || !gizmo) return;"
            "    if (mode === 'move' && lastRay) {"
            "      gizmoState.finalCommit = {"
            "        trigger, name: 'ecoloc_gizmo_move',"
            "        args: [gizmo.array_id, lastRay.origin, lastRay.dir, false, Boolean(commit)],"
            "      };"
            "      pumpGizmoQueue();"
            "    } else if (mode === 'rotate') {"
            "      gizmoState.finalCommit = {"
            "        trigger, name: 'ecoloc_gizmo_rotate',"
            "        args: [gizmo.array_id, lastDelta, false, Boolean(commit)],"
            "      };"
            "      pumpGizmoQueue();"
            "    }"
            "  };"
            "  window.__ecolocGizmoKeyDown = (e, gizmo, triggerFn) => {"
            "    if (!e || !gizmo || !gizmo.array_id || !triggerFn) return;"
            "    const tag = (e.target && e.target.tagName || '').toLowerCase();"
            "    if (tag === 'input' || tag === 'textarea' || tag === 'select') return;"
            "    if (e.key === 'Escape') { triggerFn('ecoloc_gizmo_key', [gizmo.array_id, 0, 0, 0, 'camera']); return; }"
            "    const stepMm = e.shiftKey ? 5 : 1;"
            "    const stepDeg = e.shiftKey ? 1 : 5;"
            "    if (e.key === 'ArrowRight') { e.preventDefault(); triggerFn('ecoloc_gizmo_key', [gizmo.array_id, stepMm, 0, 0, 'move']); }"
            "    else if (e.key === 'ArrowLeft') { e.preventDefault(); triggerFn('ecoloc_gizmo_key', [gizmo.array_id, -stepMm, 0, 0, 'move']); }"
            "    else if (e.key === 'ArrowDown') { e.preventDefault(); triggerFn('ecoloc_gizmo_key', [gizmo.array_id, 0, stepMm, 0, 'move']); }"
            "    else if (e.key === 'ArrowUp') { e.preventDefault(); triggerFn('ecoloc_gizmo_key', [gizmo.array_id, 0, -stepMm, 0, 'move']); }"
            "    else if (e.key === 'q' || e.key === 'Q') { e.preventDefault(); triggerFn('ecoloc_gizmo_key', [gizmo.array_id, 0, 0, -stepDeg, 'rotate']); }"
            "    else if (e.key === 'e' || e.key === 'E') { e.preventDefault(); triggerFn('ecoloc_gizmo_key', [gizmo.array_id, 0, 0, stepDeg, 'rotate']); }"
            "    else if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); triggerFn('ecoloc_gizmo_key', [gizmo.array_id, 0, 0, 0, 'delete']); }"
            "  };"
            "  window.addEventListener('blur', () => window.__ecolocGizmoPointerEnd(null, false));"
            "})();"
            "(() => {"
            "  const KEY_TOP = 'ecoloc_left_top_ratio';"
            "  const KEY_COL = 'ecoloc_side_col_pct';"
            "  let splitDrag = null;"
            "  let resizeRaf = null;"
            "  const scheduleResize = () => {"
            "    if (resizeRaf !== null) return;"
            "    resizeRaf = requestAnimationFrame(() => {"
            "      resizeRaf = null;"
            "      window.dispatchEvent(new Event('resize'));"
            "    });"
            "  };"
            "  const applySavedRatios = () => {"
            "    try {"
            "      const savedTop = parseFloat(localStorage.getItem(KEY_TOP) || '');"
            "      const leftCol = document.getElementById('left-column');"
            "      if (leftCol && Number.isFinite(savedTop) && savedTop >= 20 && savedTop <= 78) {"
            "        leftCol.style.setProperty('--left-top-ratio', savedTop.toFixed(2) + '%');"
            "      }"
            "      const savedCol = parseFloat(localStorage.getItem(KEY_COL) || '');"
            "      const views = document.getElementById('workbench-views');"
            "      if (views && Number.isFinite(savedCol) && savedCol >= 16 && savedCol <= 55) {"
            "        views.style.setProperty('--side-col-pct', savedCol.toFixed(2) + '%');"
            "      }"
            "    } catch (_) {}"
            "  };"
            "  const endSplit = () => {"
            "    if (!splitDrag) return;"
            "    if (splitDrag.el && splitDrag.el.classList) splitDrag.el.classList.remove('is-dragging');"
            "    document.body.classList.remove('is-splitting-col', 'is-splitting-row');"
            "    splitDrag = null;"
            "    scheduleResize();"
            "  };"
            "  window.__ecolocSplitterDown = (e, axis) => {"
            "    if (!e || e.button !== 0) return;"
            "    const el = e.currentTarget;"
            "    const target = axis === 'row'"
            "      ? document.getElementById('left-column')"
            "      : document.getElementById('workbench-views');"
            "    if (!el || !target) return;"
            "    e.preventDefault();"
            "    const rect = target.getBoundingClientRect();"
            "    if (!(rect.width > 10 && rect.height > 10)) return;"
            "    splitDrag = { axis, el, target, rect, pointerId: e.pointerId };"
            "    el.classList.add('is-dragging');"
            "    document.body.classList.add(axis === 'row' ? 'is-splitting-row' : 'is-splitting-col');"
            "    try { el.setPointerCapture(e.pointerId); } catch (_) {}"
            "  };"
            "  window.__ecolocSplitterMove = (e) => {"
            "    if (!splitDrag || !e) return;"
            "    e.preventDefault();"
            "    const rect = splitDrag.target.getBoundingClientRect();"
            "    if (splitDrag.axis === 'row') {"
            "      if (!(rect.height > 10)) return;"
            "      const pct = Math.min(78, Math.max(20, ((e.clientY - rect.top) / rect.height) * 100));"
            "      splitDrag.target.style.setProperty('--left-top-ratio', pct.toFixed(2) + '%');"
            "      try { localStorage.setItem(KEY_TOP, pct.toFixed(2)); } catch (_) {}"
            "    } else {"
            "      if (!(rect.width > 10)) return;"
            "      const minPct = Math.max(16, (268 / rect.width) * 100);"
            "      const maxPct = Math.min(55, ((rect.width - 390) / rect.width) * 100);"
            "      const raw = ((rect.right - e.clientX) / rect.width) * 100;"
            "      const pct = Math.min(Math.max(minPct, maxPct), Math.max(minPct, raw));"
            "      splitDrag.target.style.setProperty('--side-col-pct', pct.toFixed(2) + '%');"
            "      try { localStorage.setItem(KEY_COL, pct.toFixed(2)); } catch (_) {}"
            "      scheduleResize();"
            "    }"
            "  };"
            "  window.__ecolocSplitterUp = (e) => {"
            "    if (!splitDrag) return;"
            "    try {"
            "      if (e && splitDrag.el && splitDrag.el.releasePointerCapture) {"
            "        splitDrag.el.releasePointerCapture(e.pointerId);"
            "      }"
            "    } catch (_) {}"
            "    endSplit();"
            "  };"
            "  window.__ecolocSplitterReset = (axis) => {"
            "    if (axis === 'row') {"
            "      const leftCol = document.getElementById('left-column');"
            "      if (leftCol) leftCol.style.removeProperty('--left-top-ratio');"
            "      try { localStorage.removeItem(KEY_TOP); } catch (_) {}"
            "    } else {"
            "      const views = document.getElementById('workbench-views');"
            "      if (views) views.style.removeProperty('--side-col-pct');"
            "      try { localStorage.removeItem(KEY_COL); } catch (_) {}"
            "      scheduleResize();"
            "    }"
            "  };"
            "  window.addEventListener('blur', endSplit);"
            "  requestAnimationFrame(applySavedRatios);"
            "})();"
        )
        with html.Header(classes="topbar"):
            with html.Div(classes="wordmark"):
                with html.Span(classes="logo", raw_attrs=['aria-hidden="true"']):
                    for _ in range(4):
                        html.I()
                html.Span("ECoLoc")
                html.Span(wb.case.label, classes="demo-label")
                html.Span(wb.case.case_id + " / {{ active_placement }}", classes="mono header-id")
            with html.Div(classes="topbar-actions"):
                with html.Span(classes="save-pill", id="save-state", v_bind_class=("'tone-' + save_tone",)):
                    html.Span(classes="pill-dot", raw_attrs=['aria-hidden="true"'])
                    html.Span("{{ save_state }}")
                if wb.import_home:
                    html.A("返回电极定位", href=wb.import_home, classes="quiet", id="case-import-home")
                html.A(
                    "多窗口预览 ↗",
                    href="/?ui=multiview",
                    target="_blank",
                    rel="noopener",
                    classes="nav-tab-btn",
                    id="open-multiview",
                    title="在新标签页打开多窗口 2D/3D 联动预览（支持最多 6 窗格自定义图层）",
                )
                html.A(
                    "实时功率分析 ↗",
                    href="/?ui=power",
                    target="_blank",
                    rel="noopener",
                    classes="nav-tab-btn",
                    id="open-power-analysis",
                    title="在新标签页打开空间与实时功率分析工作区",
                )
                html.Button("撤销", id="undo-placement", click=wb.undo, type="button",
                            classes="quiet", disabled=("!can_undo",), title="撤销上一步修改")
                html.Button("重做", id="redo-placement", click=wb.redo, type="button",
                            classes="quiet", disabled=("!can_redo",), title="恢复已撤销的修改")
                html.Button("重开", id="reopen-placement", click=wb.reopen, type="button",
                            classes="quiet", disabled=("!can_reopen",), title="从磁盘重开已保存的摆位")
                html.Button("保存摆位", id="save-placement", click=wb.save, type="button",
                            disabled=("adjusting_array",))
                html.Button("导出坐标", id="export-placement", click=wb.export,
                            classes="primary", type="button", disabled=("adjusting_array",))

        with html.Main(classes="shell"):
            build_placement_controls(wb)
            with html.Div(
                classes="mode-banner", v_if=("mode_banner",),
                v_bind_class=("'tone-' + mode_tone",), role="status",
            ):
                html.Span("{{ mode_banner }}")
                html.Button("退出当前模式", type="button", classes="quiet mode-exit", click=wb.exit_active_mode)
            with html.Div(classes="views", id="workbench-views"):
                build_scene_panel(wb)
                html.Div(
                    id="views-width-splitter",
                    classes="pane-splitter splitter-vertical",
                    role="separator",
                    tabindex="0",
                    title="拖动调整「三维皮层与包络面」与右侧控制栏宽度比例（双击恢复默认）",
                    raw_attrs=[
                        'aria-orientation="vertical"',
                        'aria-label="调整左右工作区宽度比例"',
                        '@pointerdown="window.__ecolocSplitterDown($event, \'col\')"',
                        '@pointermove="window.__ecolocSplitterMove($event)"',
                        '@pointerup="window.__ecolocSplitterUp($event)"',
                        '@pointercancel="window.__ecolocSplitterUp($event)"',
                        '@dblclick="window.__ecolocSplitterReset(\'col\')"',
                    ],
                )
                with html.Div(classes="left-column", id="left-column"):
                    build_scene_param_toolbar(wb)
                    html.Div(
                        id="left-height-splitter",
                        classes="pane-splitter splitter-horizontal",
                        role="separator",
                        tabindex="0",
                        title="拖动调整右上「三维显示参数」与右下「电极放置 / 触点详情」高度比例（双击恢复默认）",
                        raw_attrs=[
                            'aria-orientation="horizontal"',
                            'aria-label="调整右侧上下栏高度比例"',
                            '@pointerdown="window.__ecolocSplitterDown($event, \'row\')"',
                            '@pointermove="window.__ecolocSplitterMove($event)"',
                            '@pointerup="window.__ecolocSplitterUp($event)"',
                            '@pointercancel="window.__ecolocSplitterUp($event)"',
                            '@dblclick="window.__ecolocSplitterReset(\'row\')"',
                        ],
                    )
                    build_left_panel(wb)
            with html.Footer(classes="statusbar"):
                with html.Div(classes="status", id="status", role="status",
                              v_bind_class=("message_kind",)):
                    html.Span(classes="status-dot", raw_attrs=['aria-hidden="true"'])
                    html.Span("{{ message }}")
                with html.Div(classes="download-area", v_if=("downloads.length",)):
                    html.A("{{ file.name }}", v_for="file in downloads", key=("file.name",),
                           href=("file.url",), download=("file.name",))
                html.P("{{ export_dir }}", classes="export-path mono", v_if=("export_dir",))


def build_placement_controls(wb):
    with html.Section(classes="control-card", raw_attrs=['aria-label="摆位与阵列设置"']):
        with html.Div(classes="control-row"):
            with html.Div(classes="control-group"):
                with html.Label(classes="compact-field"):
                    html.Span("摆位")
                    with html.Select(
                        id="active-placement", v_model=("active_placement", wb.project.active),
                        change=(wb.switch_placement, "[$event.target.value]"),
                    ):
                        html.Option("{{ position.label }}", v_for="position in placements",
                                    key=("position.id",), value=("position.id",))
                with html.Label(classes="compact-field"):
                    html.Span("手术阶段")
                    html.Input(type="text", id="placement-stage", v_model=("stage", ""),
                               placeholder="如切除前",
                               change=(wb.update_placement_details, "[stage, recorded_at, cable_exit]"))
                with html.Label(classes="compact-field"):
                    html.Span("记录时间")
                    html.Input(type="text", id="placement-time", v_model=("recorded_at", ""),
                               placeholder="如 10:25",
                               change=(wb.update_placement_details, "[stage, recorded_at, cable_exit]"))
            with html.Div(classes="control-actions"):
                html.Span(
                    "{{ electrode_arrays.length ? (electrode_arrays.length + ' 块电极 · ') : '' }}{{ placement_note }}",
                    classes="summary-chip mono",
                )
                html.Button("复制为新摆位", id="add-placement", click=wb.add_placement,
                            type="button", classes="quiet")
                with html.Details(classes="inline-popover", v_if=("revisions.length",)):
                    html.Summary("历史版本 ({{ revisions.length }})")
                    with html.Div(classes="popover-body"):
                        with html.Select(v_model=("revision_id", "")):
                            html.Option("{{ revision }}", v_for="revision in revisions",
                                        key=("revision",), value=("revision",))
                        html.Button("载入所选版本", type="button", id="load-revision",
                                    click=(wb.restore_revision, "[revision_id]"))


def build_array_panel(wb):
    with html.Div(
        classes="left-array-pane",
        id="template-panel",
        v_show=("left_tab === 'arrays'",),
        raw_attrs=['aria-label="新建网格或条带"'],
    ):
        with html.Div(classes="left-array-body"):
            with html.Div(classes="array-preset-row"):
                with html.Label(classes="compact-field array-preset-field"):
                    html.Span("电极预设")
                    with html.Select(
                        id="array-preset-select",
                        v_model=("selected_array_preset", "grid-4x8-10"),
                        change=(wb.apply_array_preset, "[$event.target.value]"),
                    ):
                        html.Option(
                            "{{ preset.label }}",
                            v_for="preset in array_presets",
                            key=("preset.id",),
                            value=("preset.id",),
                        )
                        html.Option("自定义电极规格", value="custom")
            with html.Div(classes="template-fields-grid"):
                with html.Label(classes="template-field"):
                    html.Span("前缀")
                    html.Input(type="text", v_model=("template_prefix", "G"), maxlength=12,
                               classes="prefix-input")
                for label, model, default, step in (
                    ("行", "template_rows", 4, 1),
                    ("列", "template_columns", 8, 1),
                    ("间距 mm", "template_pitch", 10, .5),
                    ("触点 Ø", "template_diameter", 2.3, .1),
                    ("硅胶厚", "template_thickness", .65, .05),
                ):
                    with html.Label(classes="template-field"):
                        html.Span(label)
                        html.Input(
                            type="number", v_model=(model, default), min=.1, step=step,
                            raw_attrs=['@input="selected_array_preset = \'custom\'"'],
                        )
            with html.Div(classes="template-action-row"):
                html.Button(
                    "{{ placing_array ? '退出单击放置' : '单击脑面放置电极' }}",
                    id="start-place-array",
                    type="button",
                    classes="primary-soft",
                    v_bind_class=("placing_array ? 'is-placing' : ''",),
                    click=(
                        wb.toggle_place_array_mode,
                        "[template_rows, template_columns, template_pitch, template_prefix, "
                        "template_diameter, template_thickness]",
                    ),
                    disabled=("adjusting_array",),
                    title="开启后在三维默认贴合面单击 1 次放置 1 片半透明 ECoG 电极，放置完成即自动退出放置模式",
                )
            with html.Div(
                classes="array-overlap-banner",
                id="array-overlap-banner",
                v_if=("array_overlap_warning",),
                role="status",
            ):
                html.Span("⚠ {{ array_overlap_warning }}")
            with html.Div(classes="electrode-array-list", id="electrode-array-list", v_if=("electrode_arrays.length",)):
                with html.Div(
                    v_for="arr in electrode_arrays",
                    key=("arr.id",),
                    classes="electrode-array-card",
                    v_bind_class=("[arr.id === active_array_id ? 'is-active' : '', arr.visible ? '' : 'is-hidden']"),
                    click=(wb.select_electrode_array, "[arr.id]"),
                ):
                    with html.Div(classes="electrode-array-head"):
                        html.Span(
                            classes="array-color-dot",
                            style=("{ backgroundColor: arr.silicone_color, opacity: Math.max(0.35, arr.silicone_opacity) }",),
                        )
                        html.Span("{{ arr.name }}", classes="array-card-name")
                        html.Span("{{ arr.spec }}", classes="array-card-spec mono")
                        html.Span("重叠", classes="array-overlap-pill", v_if=("arr.has_overlap",))
                    with html.Div(classes="electrode-array-actions"):
                        html.Button(
                            "{{ arr.visible ? '隐藏' : '显示' }}",
                            type="button", classes="quiet array-mini-btn",
                            raw_attrs=['@click.stop="trigger(\'ecoloc_array_action\', [arr.id, \'toggle_visible\'])"'],
                        )
                        html.Button(
                            "{{ arr.locked ? '解锁' : '锁定' }}",
                            type="button", classes="quiet array-mini-btn",
                            v_bind_class=("arr.locked ? 'active' : ''",),
                            raw_attrs=['@click.stop="trigger(\'ecoloc_array_action\', [arr.id, \'toggle_locked\'])"'],
                        )
                        html.Button(
                            "复制",
                            type="button", classes="quiet array-mini-btn",
                            raw_attrs=['@click.stop="trigger(\'ecoloc_array_action\', [arr.id, \'duplicate\'])"'],
                        )
                        html.Button(
                            "删除",
                            type="button", classes="quiet array-mini-btn is-danger",
                            raw_attrs=['@click.stop="trigger(\'ecoloc_array_action\', [arr.id, \'delete\'])"'],
                        )
            with html.Div(classes="active-array-editor", id="active-array-editor", v_if=("active_array",)):
                with html.Div(classes="active-array-prop-row"):
                    with html.Label(classes="compact-field"):
                        html.Span("硅胶色")
                        html.Input(
                            type="color",
                            classes="layer-swatch",
                            value=("active_array.silicone_color",),
                            input=(wb.update_active_array_style, "['silicone_color', $event.target.value]"),
                        )
                    with html.Label(classes="compact-field active-array-opacity"):
                        html.Span("透明度 {{ Math.round(active_array.silicone_opacity * 100) }}%")
                        html.Input(
                            type="range", min=.10, max=.90, step=.05,
                            value=("active_array.silicone_opacity",),
                            input=(wb.update_active_array_style, "['silicone_opacity', $event.target.value]"),
                        )
                    with html.Label(classes="compact-field"):
                        html.Span("出线边")
                        with html.Select(
                            value=("active_array.cable_edge",),
                            change=(wb.update_active_array_style, "['cable_edge', $event.target.value]"),
                        ):
                            html.Option("右侧", value="right")
                            html.Option("左侧", value="left")
                            html.Option("顶部", value="top")
                            html.Option("底部", value="bottom")
                with html.Div(classes="array-nudge-grid", v_if=("!active_array.locked",)):
                    for name, label, motion in (
                        ("arr-row-back", "行 −1 mm", "[-1, 0, 0]"),
                        ("arr-row-fwd", "行 +1 mm", "[1, 0, 0]"),
                        ("arr-col-back", "列 −1 mm", "[0, -1, 0]"),
                        ("arr-col-fwd", "列 +1 mm", "[0, 1, 0]"),
                        ("arr-rot-ccw", "旋转 −5°", "[0, 0, -5]"),
                        ("arr-rot-cw", "旋转 +5°", "[0, 0, 5]"),
                    ):
                        html.Button(
                            label, id=name, type="button", classes="quiet",
                            click=(wb.nudge_active_array, motion),
                        )


def build_left_panel(wb):
    with html.Section(classes="panel left-panel inspector", id="left-bottom-panel", raw_attrs=['aria-label="触点详情"']):
        with html.Div(classes="panel-head left-panel-head"):
            with html.Div(classes="left-tabs", role="tablist", raw_attrs=['aria-label="电极放置与触点视图"']):
                html.Button(
                    "电极放置", id="left-tab-arrays", type="button", role="tab", classes="left-tab",
                    v_bind_class=("left_tab === 'arrays' ? 'active' : ''",),
                    raw_attrs=[':aria-selected="left_tab === \'arrays\'"'],
                    click=(wb.set_left_tab, "['arrays']"),
                )
                html.Button(
                    "触点详情", id="left-tab-contacts", type="button", role="tab", classes="left-tab",
                    v_bind_class=("left_tab === 'contacts' ? 'active' : ''",),
                    raw_attrs=[':aria-selected="left_tab === \'contacts\'"'],
                    click=(wb.set_left_tab, "['contacts']"),
                )
                if wb.case.photos:
                    html.Button(
                        "术野照片", id="left-tab-photo", type="button", role="tab", classes="left-tab",
                        v_if=("photos.length",),
                        v_bind_class=("left_tab === 'photo' ? 'active' : ''",),
                        raw_attrs=[':aria-selected="left_tab === \'photo\'"'],
                        click=(wb.set_left_tab, "['photo']"),
                    )
            html.Span(
                "{{ left_tab === 'arrays' "
                "? (electrode_arrays.length ? (electrode_arrays.length + ' 块电极') : placement_note) "
                ": (contact_grid_cols ? (contact_grid_rows + ' × ' + contact_grid_cols + ' 阵列') "
                ": ('共 ' + contacts.length + ' 触点')) }}",
                classes="left-progress mono",
            )
        build_array_panel(wb)
        build_inspector(wb)
        if wb.case.photos:
            build_photo_panel(wb)


def build_photo_panel(wb):
    with html.Div(
        classes="photo-pane", id="photo-pane",
        v_if=("photos.length",),
        v_show=("left_tab === 'photo'",),
        raw_attrs=['aria-label="术野照片"'],
    ):
        with html.Div(classes="photo-toolbar"):
            html.P("{{ photo_subtitle }}", classes="photo-subtitle")
            with html.Div(classes="panel-actions"):
                with html.Select(id="photo-select", v_if=("photos.length > 1",), v_model=("active_photo", ""),
                                 change=(wb.set_photo, "[$event.target.value]")):
                    html.Option("{{ photo.label }}", v_for="photo in photos",
                                key=("photo.id",), value=("photo.id",))
                html.Button("关联到摆位", type="button", classes="quiet",
                            v_if=("photo_url && !photo_attached",), click=wb.attach_photo)
                html.Button("导出像素坐标", id="export-photo", type="button", classes="quiet",
                            v_if=("photo_url && photo_attached",), click=wb.export_photo)
        photo_click = (
            "[($event.clientX - $event.currentTarget.getBoundingClientRect().left)"
            " / $event.currentTarget.getBoundingClientRect().width,"
            " ($event.clientY - $event.currentTarget.getBoundingClientRect().top)"
            " / $event.currentTarget.getBoundingClientRect().height]"
        )
        with html.Div(classes="stage photo-stage", id="photo-stage",
                      v_bind_class=("editing ? 'editing' : ''",),
                      v_if=("photo_url",), style=("{ aspectRatio: photo_aspect }",),
                      click=(wb.click_photo, photo_click)):
            html.Img(src=("photo_url",), alt="当前摆位的术野照片", draggable="false")
            html.Button(
                "{{ contact.name }}",
                type="button", classes="photo-pin", v_for="contact in photo_markers",
                key=("contact.name",),
                id=("'photo-' + contact.name",),
                style=("{ left: contact.left + '%', top: contact.top + '%' }",),
                v_bind_class=("contact.name === selected ? 'selected' : ''",),
                raw_attrs=[
                    ':aria-label="\'照片触点 \' + contact.name"',
                    ':aria-pressed="contact.name === selected"',
                ],
                tabindex=("editing ? -1 : 0",),
                click=(wb.select, "[contact.name]"),
            )
            html.Span(
                v_for="point in registration_marks", classes="projection-mark", title=("point.label",),
                style=("{ left: point.left + '%', top: point.top + '%' }",),
            )
            html.Span(
                "{{ mark.label }}", v_for="mark in landmark_markers", key=("mark.label",),
                classes="landmark-marker", v_bind_class=("mark.holdout ? 'holdout' : ''",),
                style=("{ left: mark.left + '%', top: mark.top + '%' }",),
            )


def build_scene_panel(wb):
    with html.Section(classes="panel scene-panel", raw_attrs=['aria-label="三维皮层"']):
        with html.Div(classes="panel-head scene-panel-head"):
            with html.Div(classes="scene-title-block"):
                html.H2("三维皮层与包络面")
                html.P(
                    f"{wb.case.frame_id} · mm · 贴合目标：{{{{ placement_surface_label || '缺少可见包络面' }}}}",
                    id="placement-surface",
                    v_bind_class=("placement_surface_label ? 'target-ready' : 'target-missing'",),
                )
            with html.Div(classes="panel-actions scene-head-meta"):
                with html.Span(
                    classes="scene-mode-pill",
                    id="scene-mode-pill",
                    role="status",
                    v_bind_class=("'tone-' + scene_mode_tone",),
                ):
                    html.Span(classes="pill-dot", raw_attrs=['aria-hidden="true"'])
                    html.Span("{{ scene_mode_label }}")
        with html.Div(
            classes="stage scene-stage", id="scene-stage", tabindex="0",
            style=("{ aspectRatio: overlay ? photo_aspect : '4/3' }",),
            v_bind_class=("[editing ? 'editing' : '', overlay ? 'is-overlay' : '', placing_array ? 'is-placing' : '']",),
            raw_attrs=[
                '@pointerdown.capture="window.__ecolocGizmoPointerDown($event, trame.refs.scene_view || $refs.scene_view, array_gizmo, trigger)"',
                '@pointermove.capture="window.__ecolocGizmoPointerMove($event, trame.refs.scene_view || $refs.scene_view, array_gizmo, trigger)"',
                '@pointerup.capture="window.__ecolocGizmoPointerEnd($event, true)"',
                '@pointercancel.capture="window.__ecolocGizmoPointerEnd($event, false)"',
                '@click.capture="window.__ecolocGizmoSuppressClick($event)"',
                '@keydown="window.__ecolocGizmoKeyDown($event, array_gizmo, trigger)"',
            ],
        ):
            wb.view = vtk.VtkLocalView(
                wb.scene.plotter.render_window,
                ref="scene_view",
                picking_modes=("pickModes", ["click"]),
                interactor_events=("scene_interactor_events", ["EndAnimation", "StartRotate"]),
                StartRotate=(
                    "if (camera_preset || camera_axis_hint !== default_axis_hint) {"
                    "  camera_preset = '';"
                    "  camera_axis_hint = default_axis_hint;"
                    "}"
                ),
                click=(wb.click_scene, "[$event, window.__ecolocGetCamera(trame.refs.scene_view || $refs.scene_view)]"),
            )
            with html.Div(
                v_if=("overlay",), classes="scene-photo-overlay",
                click=(wb.click_overlay, (
                    "[($event.clientX - $event.currentTarget.getBoundingClientRect().left)"
                    " / $event.currentTarget.getBoundingClientRect().width,"
                    " ($event.clientY - $event.currentTarget.getBoundingClientRect().top)"
                    " / $event.currentTarget.getBoundingClientRect().height]"
                )),
            ):
                html.Img(src=("photo_url",), alt="叠加对齐照片", style=("{ opacity: overlay_opacity }",))
            html.Span("{{ camera_axis_hint }}", id="scene-axis-hud", classes="axis mono", v_if=("!overlay",))
            html.Span(
                "",
                id="gizmo-drag-hud",
                classes="gizmo-live-pill mono",
                v_if=("array_gizmo && !overlay && !placing_array",),
            )
            html.Span(
                "{{ landmark_mode === 'scene' ? '点击对应三维地标' : landmark_mode === 'photo' ? '先点选照片地标' : "
                "field_centre_mode ? '在包络面点选术野中心' : placing_array ? '单击包络面放置 1 片半透明 ECoG 电极（落位后自动退出）' : "
                "(overlay ? '手动对齐 · 开启标注后点选' : editing ? "
                "(placement_surface_label ? '点击包络面更新坐标' : '三维标注需要可见包络面') : "
                "'拖动旋转 · 滚轮缩放 · 单击电极可选中拖移/旋转') }}",
                classes="view-instructions",
            )
            with html.Div(
                classes="scene-camera-dock",
                id="scene-toolbar",
                role="toolbar",
                v_if=("!overlay",),
                raw_attrs=[
                    'aria-label="解剖方位视角工具栏 (RAS+)"',
                    "@pointerdown.stop",
                    "@click.stop",
                ],
            ):
                with html.Div(
                    classes="scene-preset-group",
                    role="group",
                    raw_attrs=['aria-label="解剖方位视角预设 (RAS+)"'],
                ):
                    html.Span(
                        "RAS+",
                        classes="ras-tag mono",
                        title="个体原始 Scanner RAS+ 解剖坐标轴（切换视角保留当前焦点与缩放）",
                    )
                    for preset in CAMERA_PRESETS:
                        pid = preset["id"]
                        html.Button(
                            preset["label"],
                            id=f"camera-preset-{pid}",
                            type="button",
                            classes="preset-btn",
                            v_bind_class=(f"camera_preset === '{pid}' ? 'active' : ''",),
                            disabled=("overlay",),
                            title=preset["title"],
                            raw_attrs=[f':aria-pressed="camera_preset === \'{pid}\'"'],
                            click=(wb.set_camera_preset, f"['{pid}', window.__ecolocGetCamera(trame.refs.scene_view || $refs.scene_view)]"),
                        )
                    html.Button(
                        "重置视角",
                        id="reset-camera",
                        type="button",
                        classes="quiet reset-cam-btn",
                        title="恢复初始视角与默认缩放",
                        click=wb.reset_camera,
                    )
                    with html.Label(
                        classes="toggle-chip pivot-toggle",
                        id="pivot-electrode-label",
                        title="勾选后以当前电极中心作为三维旋转与聚焦中心；取消勾选时以大脑中心为旋转中心",
                    ):
                        html.Input(
                            type="checkbox",
                            id="pivot-electrode-toggle",
                            checked=("pivot_on_electrode",),
                            disabled=("overlay",),
                            change=(
                                wb.toggle_electrode_pivot,
                                "[$event.target.checked, window.__ecolocGetCamera(trame.refs.scene_view || $refs.scene_view)]",
                            ),
                        )
                        html.Span("电极中心旋转")
            with html.Div(classes="power-legend", v_if=("power_legend",)):
                html.Span(classes="power-gradient")
                html.Span("{{ power_legend }}")
        if wb.case.photos:
            with html.Div(classes="scene-drawers"):
                build_registration_controls(wb)


def build_scene_param_toolbar(wb):
    has_envelope = bool(wb.has_t1_brain or wb.case.brain is not None)
    has_vascular = bool(
        wb.has_vascular_3d or wb.has_vascular_search or wb.state.vascular_methods or wb.state.vascular_loaded
    )
    has_cortical = bool(getattr(wb, "cortical_layers", None))
    visibility_expr = " || ".join([
        "layers.length",
        *(["true"] if (has_envelope or wb.has_t1_3d or has_cortical) else []),
        *([
            "has_vascular_3d || has_vascular_search || vascular_methods.length || vascular_loaded"
        ] if has_vascular else []),
    ])
    with html.Section(
        classes="panel left-scene-panel",
        id="scene-param-bar",
        role="region",
        v_if=(visibility_expr,),
        raw_attrs=['aria-label="三维场景参数工具栏"'],
    ):
        with html.Div(classes="panel-head left-scene-head"):
            with html.Div(
                classes="left-tabs scene-param-tabs",
                role="tablist",
                raw_attrs=['aria-label="三维显示参数标签"'],
            ):
                html.Button(
                    "图层显示",
                    id="scene-tab-layers",
                    type="button",
                    role="tab",
                    classes="left-tab",
                    v_if=("layers.length",),
                    v_bind_class=("scene_param_tab === 'layers' ? 'active' : ''",),
                    raw_attrs=[':aria-selected="scene_param_tab === \'layers\'"'],
                    click=(wb.set_scene_param_tab, "['layers']"),
                )
                if has_cortical:
                    html.Button(
                        "皮层脑区",
                        id="scene-tab-parcellation",
                        type="button",
                        role="tab",
                        classes="left-tab",
                        v_if=("has_cortical_layers",),
                        v_bind_class=("scene_param_tab === 'parcellation' ? 'active' : ''",),
                        raw_attrs=[':aria-selected="scene_param_tab === \'parcellation\'"'],
                        click=(wb.set_scene_param_tab, "['parcellation']"),
                    )
                if has_envelope:
                    html.Button(
                        "包络面",
                        id="scene-tab-envelope",
                        type="button",
                        role="tab",
                        classes="left-tab",
                        v_bind_class=("scene_param_tab === 'envelope' ? 'active' : ''",),
                        raw_attrs=[':aria-selected="scene_param_tab === \'envelope\'"'],
                        click=(wb.set_scene_param_tab, "['envelope']"),
                    )
                if wb.has_t1_3d:
                    html.Button(
                        "三维 T1",
                        id="scene-tab-t1",
                        type="button",
                        role="tab",
                        classes="left-tab",
                        v_bind_class=("scene_param_tab === 't1' ? 'active' : ''",),
                        raw_attrs=[':aria-selected="scene_param_tab === \'t1\'"'],
                        click=(wb.set_scene_param_tab, "['t1']"),
                    )
                if has_vascular:
                    html.Button(
                        "三维血管",
                        id="scene-tab-vascular",
                        type="button",
                        role="tab",
                        classes="left-tab",
                        v_if=("has_vascular_3d || has_vascular_search || vascular_methods.length || vascular_loaded",),
                        v_bind_class=("scene_param_tab === 'vascular' ? 'active' : ''",),
                        raw_attrs=[':aria-selected="scene_param_tab === \'vascular\'"'],
                        click=(wb.set_scene_param_tab, "['vascular']"),
                    )
        with html.Div(classes="left-scene-body"):
            with html.Div(
                classes="scene-tab-pane layers",
                id="layers-disclosure",
                v_if=("layers.length",),
                v_show=("scene_param_tab === 'layers'",),
            ):
                with html.Div(classes="scene-tab-meta", id="layers-summary"):
                    html.Span("三维图层与透明度", classes="field-label")
                    html.Span(
                        "{{ layers_summary }}",
                        classes="drawer-badge mono",
                        v_bind_class=("placement_surface_label ? 'is-active' : 'is-warn'",),
                    )
                with html.Div(classes="layer-chips", role="group", raw_attrs=['aria-label="三维图层控制"']):
                    with html.Div(
                        v_for="layer in layers",
                        key=("layer.id",),
                        classes="layer-chip",
                        v_bind_class=(
                            "[layer.visible ? '' : 'is-hidden-layer', "
                            "layer.id === placement_surface_id ? 'is-placement-target' : '', "
                            "layer.slot || '']",
                        ),
                    ):
                        with html.Div(classes="layer-chip-main"):
                            with html.Label(classes="layer-toggle"):
                                html.Input(
                                    type="checkbox",
                                    checked=("layer.visible",),
                                    change=(wb.toggle_layer, "[layer.id, $event.target.checked]"),
                                )
                                html.Span("{{ layer.label }}", classes="layer-name")
                            html.Span(
                                "贴合",
                                classes="layer-target-pill",
                                v_if=("layer.id === placement_surface_id",),
                                title="当前三维点击与阵列贴合目标表面",
                            )
                        with html.Div(classes="layer-chip-controls"):
                            html.Input(
                                type="color",
                                classes="layer-swatch",
                                value=("layer.color",),
                                title="点击修改图层颜色",
                                raw_attrs=[':aria-label="layer.label + \' 颜色\'"'],
                                input=(wb.change_layer_color, "[layer.id, $event.target.value]"),
                            )
                            html.Button(
                                "线框",
                                type="button",
                                classes="wire-btn",
                                v_if=("!layer.is_volume",),
                                v_bind_class=("layer.wireframe ? 'active' : ''",),
                                title="切换线框/实心显示",
                                raw_attrs=[':aria-pressed="Boolean(layer.wireframe)"'],
                                click=(wb.toggle_layer_wireframe, "[layer.id]"),
                            )
                            html.Span(
                                "连续",
                                classes="layer-mode-pill",
                                v_else=True,
                                title="当前为三维连续体渲染模式",
                            )
                            html.Input(
                                type="range",
                                min=0,
                                max=1,
                                step=.05,
                                value=("layer.opacity",),
                                title="图层不透明度",
                                raw_attrs=[':aria-label="layer.label + \' 不透明度\'"'],
                                input=(wb.change_layer_opacity, "[layer.id, $event.target.value]"),
                            )
                            html.Span("{{ Math.round(layer.opacity * 100) }}%", classes="layer-opacity mono")
            if has_cortical:
                with html.Div(
                    classes="scene-tab-pane parcellation-bar",
                    id="parcellation-disclosure",
                    v_if=("has_cortical_layers",),
                    v_show=("scene_param_tab === 'parcellation'",),
                ):
                    with html.Div(classes="scene-tab-meta"):
                        html.Span("FreeSurfer 皮层脑区分区", classes="field-label")
                        html.Span(
                            "{{ !parcellation_available ? '未载入 .annot' : "
                            "(parcellation_enabled ? (parcellation_highlight || parcellation_atlas || '已着色') : '已关闭') }}",
                            classes="drawer-badge mono",
                            v_bind_class=(
                                "parcellation_available && parcellation_enabled ? 'is-active' : ''",
                            ),
                        )
                    with html.Div(classes="parcellation-controls-row"):
                        with html.Label(classes="toggle-chip", title="开启或关闭三维皮层脑区分区着色"):
                            html.Input(
                                type="checkbox",
                                id="parcellation-toggle",
                                checked=("parcellation_enabled",),
                                disabled=("!parcellation_available",),
                                change=(wb.toggle_parcellation, "[$event.target.checked]"),
                            )
                            html.Span("脑区着色")
                        with html.Label(classes="compact-field", v_if=("parcellation_atlases.length",)):
                            html.Span("图谱")
                            with html.Select(
                                id="parcellation-atlas-select",
                                v_model=("parcellation_atlas", ""),
                                change=(wb.select_parcellation_atlas, "[$event.target.value]"),
                            ):
                                html.Option(
                                    "{{ atlas.label }}",
                                    v_for="atlas in parcellation_atlases",
                                    key=("atlas.id",),
                                    value=("atlas.id",),
                                )
                        with html.Label(classes="compact-field", v_if=("parcellation_available",)):
                            html.Span("配色")
                            with html.Select(
                                id="parcellation-palette-select",
                                v_model=("parcellation_palette", "muted"),
                                change=(wb.select_parcellation_palette, "[$event.target.value]"),
                            ):
                                html.Option("柔和解剖配色", value="muted")
                                html.Option("FreeSurfer 原色", value="vivid")
                        html.Button(
                            "清除高亮",
                            id="parcellation-clear-highlight",
                            type="button",
                            classes="quiet",
                            v_if=("parcellation_highlight",),
                            click=(wb.toggle_parcellation_highlight, "['']"),
                        )
                    with html.Div(classes="parcellation-import-row"):
                        with html.Label(classes="compact-field"):
                            html.Span("目标皮层")
                            with html.Select(
                                id="parcellation-import-layer",
                                v_model=("parcellation_import_layer", ""),
                            ):
                                html.Option(
                                    "{{ item.label }}",
                                    v_for="item in parcellation_layer_options",
                                    key=("item.id",),
                                    value=("item.id",),
                                )
                        html.Input(
                            type="text",
                            id="parcellation-import-path",
                            classes="parcellation-path-input mono",
                            v_model=("parcellation_import_path", ""),
                            placeholder="输入 FreeSurfer .annot 路径（如 lh.aparc.annot）",
                        )
                        html.Button(
                            "载入 .annot",
                            id="parcellation-import-btn",
                            type="button",
                            classes="quiet",
                            click=(wb.import_surface_annot, "[parcellation_import_layer, parcellation_import_path]"),
                        )
                    with html.Div(classes="parcellation-legend-section", v_if=("parcellation_legend.length",)):
                        with html.Div(classes="parcellation-legend-head"):
                            html.Input(
                                type="search",
                                id="parcellation-filter-input",
                                classes="parcellation-filter-input",
                                v_model=("parcellation_filter", ""),
                                placeholder="筛选脑区名称（如 precentral）…",
                            )
                            html.Span(
                                "{{ parcellation_legend.length }} 个脑区 · 点击高亮",
                                classes="field-label mono",
                            )
                        with html.Div(
                            classes="parcellation-legend-grid",
                            id="parcellation-legend-grid",
                            role="group",
                            raw_attrs=['aria-label="皮层脑区图例"'],
                        ):
                            with html.Button(
                                type="button",
                                classes="parcellation-chip",
                                v_for="reg in parcellation_legend.filter(r => !parcellation_filter || r.name.toLowerCase().includes(parcellation_filter.toLowerCase()))",
                                key=("reg.name",),
                                v_bind_class=("parcellation_highlight === reg.name ? 'active' : ''",),
                                title=("reg.name + ' (' + (reg.hemispheres.join('/') || 'cortex') + ')'",),
                                click=(wb.toggle_parcellation_highlight, "[reg.name]"),
                            ):
                                html.Span(
                                    classes="parcellation-swatch",
                                    style=("{ backgroundColor: reg.color }",),
                                )
                                html.Span("{{ reg.name }}", classes="parcellation-chip-name mono")
            if has_envelope:
                envelope_disabled = (
                    "busy_envelope || adjusting_array || Boolean(template_message) "
                    "|| field_centre_mode || Boolean(landmark_mode)"
                )
                with html.Div(
                    classes="scene-tab-pane envelope-bar",
                    id="envelope-disclosure",
                    v_show=("scene_param_tab === 'envelope'",),
                ):
                    with html.Div(classes="scene-tab-meta"):
                        html.Span("包络面生成与贴合目标", classes="field-label")
                        html.Span(
                            "{{ busy_envelope ? '试算中…' : (placement_surface_label || '缺少可见包络面') }}",
                            classes="drawer-badge",
                            v_bind_class=("placement_surface_label ? 'is-target' : 'is-warn'",),
                            raw_attrs=[':title="placement_surface_label || \'缺少可见包络面\'"'],
                        )
                    with html.Label():
                        html.Span("闭运算 mm")
                        html.Input(type="number", min=0, max=12, step=.5, v_model=("envelope_close", 3.),
                                   disabled=(envelope_disabled,))
                    with html.Label():
                        html.Span("平滑 mm")
                        html.Input(type="number", min=0, max=5, step=.25, v_model=("envelope_smooth", 1.),
                                   disabled=(envelope_disabled,))
                    if wb.has_tumor_placement:
                        with html.Label(
                            classes="toggle-chip",
                            title="将脑掩膜与同网格肿瘤掩膜合并后做闭运算与平滑，修补肿瘤处皮层凹陷",
                        ):
                            html.Input(
                                type="checkbox", id="envelope-include-tumor",
                                v_model=("envelope_include_tumor", False),
                                disabled=(envelope_disabled,),
                            )
                            html.Span("合并肿瘤掩膜")
                    html.Button(
                        "试算包络面", id="build-envelope", type="button", classes="quiet",
                        click=(wb.build_envelope, "[envelope_close, envelope_smooth, envelope_include_tumor]"),
                        disabled=(envelope_disabled,),
                    )
                    with html.Label(classes="compact-field", v_if=("envelope_options.length",)):
                        html.Span("贴合目标")
                        with html.Select(
                            id="active-envelope-select",
                            v_model=("active_envelope", ""),
                            disabled=(envelope_disabled,),
                            change=(wb.select_active_envelope, "[$event.target.value]"),
                        ):
                            html.Option("{{ automatic_envelope_label }}", value="")
                            html.Option(
                                "{{ env.label }}", v_for="env in envelope_options",
                                key=("env.id",), value=("env.id",),
                            )
                    html.Button(
                        "恢复自动", id="reset-active-envelope", type="button", classes="quiet",
                        v_if=("active_envelope",),
                        disabled=(envelope_disabled,),
                        click=(wb.select_active_envelope, "['']"),
                    )
            if wb.has_t1_3d:
                with html.Div(
                    classes="scene-tab-pane t1-3d-bar",
                    id="t1-3d-disclosure",
                    v_show=("scene_param_tab === 't1'",),
                ):
                    with html.Div(classes="scene-tab-meta"):
                        html.Span("三维 T1 切面与表面模型", classes="field-label")
                        html.Span(
                            "{{ t1_3d_busy ? '处理中…' : "
                            "((t1_slice_0 || t1_slice_1 || t1_slice_2) ? "
                            "(t1_surface_loaded ? '切面+模型' : '切面开启') : "
                            "(t1_surface_loaded ? (t1_brain_only ? '脑表面' : '头部模型') : '未叠加')) }}",
                            classes="drawer-badge mono",
                            v_bind_class=(
                                "(t1_slice_0 || t1_slice_1 || t1_slice_2 || t1_surface_loaded) ? 'is-active' : ''",
                            ),
                        )
                    with html.Div(classes="t1-3d-actions"):
                        html.Button(
                            "{{ (t1_slice_0 || t1_slice_1 || t1_slice_2) ? '隐藏三维 T1 切面' : '显示三维 T1 切面' }}",
                            id="toggle-t1-slices", type="button", classes="quiet",
                            disabled=("t1_3d_busy",), click=wb.toggle_all_t1_slices,
                        )
                        html.Button(
                            "{{ t1_surface_loaded ? '✓ 已叠加 T1 3D 模型' : '叠加 T1 3D 模型' }}",
                            id="load-t1-surface", type="button", classes="quiet",
                            disabled=("t1_3d_busy || t1_surface_loaded",), click=wb.load_t1_3d_surface,
                        )
                        html.Button(
                            "{{ t1_brain_only ? '显示完整头部' : '仅显示脑表面' }}",
                            id="toggle-t1-brain-surface", type="button", classes="quiet",
                            v_if=("t1_surface_loaded",),
                            disabled=("t1_3d_busy || !has_t1_brain",),
                            title=(
                                "has_t1_brain ? (t1_brain_only ? '恢复显示完整 T1 头部表面' : '利用脑掩膜仅显示去颅骨脑表面') "
                                ": '当前病例缺少已配准的脑掩膜，无法仅显示脑表面'",
                            ),
                            raw_attrs=[':aria-pressed="t1_brain_only"'],
                            click=wb.toggle_t1_brain_surface,
                        )
                        with html.Label(classes="toggle-chip", title="切换已定位触点时自动移动三维 T1 切面"):
                            html.Input(type="checkbox", checked=("t1_follow_contact",),
                                       change=(wb.toggle_t1_follow_contact, "[$event.target.checked]"))
                            html.Span("跟随触点")
                        html.Button(
                            "对齐当前触点", id="center-t1-slices", type="button", classes="quiet",
                            v_if=("t1_slices_ready && (t1_slice_0 || t1_slice_1 || t1_slice_2)",),
                            click=wb.center_t1_on_contact,
                        )
                    with html.Div(
                        classes="t1-3d-sliders",
                        v_if=("t1_slices_ready && (t1_slice_0 || t1_slice_1 || t1_slice_2)",),
                    ):
                        for axis, title in ((0, "矢状 X"), (1, "冠状 Y"), (2, "轴向 Z")):
                            with html.Div(classes="t1-axis-control"):
                                with html.Label(classes="t1-axis-head"):
                                    html.Input(
                                        type="checkbox", checked=(f"t1_slice_{axis}",),
                                        change=(wb.toggle_t1_slice, f"[{axis}, $event.target.checked]"),
                                    )
                                    html.Span(title)
                                    html.Span(f"{{{{ t1_mm_{axis} }}}}", classes="mono t1-mm")
                                html.Input(
                                    type="range", min=0, max=(f"t1_max_{axis}",), step=1,
                                    value=(f"t1_idx_{axis}",),
                                    disabled=(f"!t1_slice_{axis}",),
                                    input=(wb.move_t1_slice, f"[{axis}, $event.target.value]"),
                                )
                        with html.Div(classes="t1-axis-control"):
                            with html.Label(classes="t1-axis-head"):
                                html.Span("切面不透明度")
                                html.Span("{{ Math.round(t1_slice_opacity * 100) }}%", classes="mono t1-mm")
                            html.Input(
                                type="range", min=.15, max=1, step=.05, value=("t1_slice_opacity",),
                                input=(wb.change_t1_slice_opacity, "[$event.target.value]"),
                            )
            if has_vascular:
                with html.Div(
                    classes="scene-tab-pane vascular-bar",
                    id="vascular-3d-disclosure",
                    v_if=("has_vascular_3d || has_vascular_search || vascular_methods.length || vascular_loaded",),
                    v_show=("scene_param_tab === 'vascular'",),
                ):
                    with html.Div(classes="scene-tab-meta"):
                        html.Span("三维血管与算法", classes="field-label")
                        html.Span(
                            "{{ vascular_3d_busy ? '重建中…' : "
                            "(vascular_method ? (vascular_method.toUpperCase() + "
                            "(vascular_render_mode === 'volume' ? ' · 连续' : "
                            "(vascular_render_mode === 'mip' ? ' · MIP' : ''))) : "
                            "(vascular_loaded ? (vascular_render_mode === 'surface' ? '已就绪' : '连续渲染') : '可载入')) }}",
                            classes="drawer-badge is-vasc mono",
                        )
                    with html.Div(classes="vascular-head"):
                        with html.Label(classes="compact-field", v_if=("vascular_methods.length",)):
                            html.Span("血管算法")
                            with html.Select(
                                id="vascular-method-select",
                                v_model=("vascular_method", ""),
                                disabled=("vascular_3d_busy",),
                                change=(wb.change_vascular_method, "[$event.target.value]"),
                            ):
                                html.Option(
                                    "{{ method.label }}",
                                    v_for="method in vascular_methods",
                                    key=("method.id",), value=("method.id",),
                                )
                        with html.Label(
                            classes="compact-field",
                            v_if=("has_vascular_continuous",),
                            title="连续体渲染与连续 MIP 基于连续血管响应强度显示，可清晰保留细小皮层血管；二值等值面仅显示阈值分割网格",
                        ):
                            html.Span("显示方式")
                            with html.Select(
                                id="vascular-render-mode-select",
                                v_model=("vascular_render_mode", "surface"),
                                disabled=("vascular_3d_busy",),
                                change=(wb.change_vascular_render_mode, "[$event.target.value]"),
                            ):
                                html.Option("二值等值面", value="surface")
                                html.Option("连续体渲染", value="volume")
                                html.Option("连续 MIP", value="mip")
                        html.Span(
                            "范围 {{ vascular_data_range }}",
                            classes="field-label mono",
                            v_if=("has_vascular_3d && vascular_data_range",),
                        )
                        html.Span(
                            "深度 {{ vascular_search_min }}–{{ vascular_search_max }} mm",
                            classes="field-label mono",
                            v_if=("has_vascular_search",),
                        )
                        html.Span(
                            "外扩 0–{{ vascular_outward_max }} mm",
                            classes="field-label mono",
                            v_if=("has_vascular_outward",),
                        )
                        html.Span(
                            "受已保存搜索区限制",
                            id="vascular-search-limited",
                            classes="drawer-badge is-warn",
                            v_if=("has_vascular_search && vascular_search_limited",),
                            title="仅基于已有响应/掩膜的搜索覆盖，上限受预处理保存的血管搜索区限制",
                        )
                        html.Span(
                            "{{ vascular_3d_busy ? '正在载入或重建血管表面…' : (vascular_stats || '血管表面就绪') }}",
                            id="vascular-stats", classes="drawer-badge vascular-stats mono",
                        )
                    with html.Div(classes="vascular-controls", v_if=("has_vascular_3d",)):
                        html.Span(
                            "{{ vascular_render_mode === 'surface' ? '强度阈值' : '显示下限' }}",
                            classes="vascular-control-label",
                        )
                        html.Input(
                            type="range", id="vascular-threshold-slider",
                            min=("vascular_min",), max=("vascular_max",), step=("vascular_step",),
                            value=("vascular_threshold",),
                            raw_attrs=['aria-label="血管强度阈值滑块"'],
                            input=(wb.set_vascular_threshold_input, "[$event.target.value]"),
                            change=(wb.apply_vascular_threshold, "[$event.target.value]"),
                        )
                        html.Input(
                            type="number", id="vascular-threshold-input",
                            step=("vascular_step",), v_model=("vascular_threshold",),
                            raw_attrs=['aria-label="血管强度阈值数值"'],
                            change=(wb.apply_vascular_threshold, "[$event.target.value]"),
                        )
                        html.Button(
                            "应用阈值", id="apply-vascular-threshold", type="button", classes="quiet",
                            disabled=("vascular_3d_busy",),
                            click=(wb.apply_vascular_threshold, "[vascular_threshold]"),
                        )
                    with html.Div(
                        classes="vascular-controls vascular-search-controls",
                        id="vascular-search-controls",
                        v_if=("has_vascular_search",),
                    ):
                        html.Span(
                            "搜索深度（mm）",
                            classes="vascular-control-label",
                            title="从脑掩膜边界向内的最大距离（mm），仅裁剪已有血管响应或掩膜覆盖范围",
                        )
                        html.Input(
                            type="range", id="vascular-search-slider",
                            min=("vascular_search_min",), max=("vascular_search_max",),
                            step=("vascular_search_step",), value=("vascular_search_depth",),
                            raw_attrs=['aria-label="搜索深度滑块（mm）"'],
                            input=(wb.set_vascular_search_depth_input, "[$event.target.value]"),
                            change=(wb.apply_vascular_search_depth, "[$event.target.value]"),
                        )
                        html.Input(
                            type="number", id="vascular-search-input",
                            min=("vascular_search_min",), max=("vascular_search_max",),
                            step=("vascular_search_step",), v_model=("vascular_search_depth",),
                            raw_attrs=['aria-label="搜索深度（mm）"'],
                            change=(wb.apply_vascular_search_depth, "[$event.target.value]"),
                        )
                        html.Button(
                            "应用深度", id="apply-vascular-search", type="button", classes="quiet",
                            disabled=("vascular_3d_busy",),
                            click=(wb.apply_vascular_search_depth, "[vascular_search_depth]"),
                        )
                    with html.Div(
                        classes="vascular-controls vascular-outward-controls",
                        id="vascular-outward-controls",
                        v_if=("has_vascular_outward",),
                    ):
                        html.Span(
                            "脑外扩展（mm）",
                            classes="vascular-control-label",
                            title="从脑掩膜边界向外扩展的最大距离（mm），仅用已有未裁剪原始概率图做三维预览",
                        )
                        html.Input(
                            type="range", id="vascular-outward-slider",
                            min=("vascular_outward_min",), max=("vascular_outward_max",),
                            step=("vascular_outward_step",), value=("vascular_outward_mm",),
                            raw_attrs=['aria-label="脑外扩展滑块（mm）"'],
                            input=(wb.set_vascular_outward_input, "[$event.target.value]"),
                            change=(wb.apply_vascular_outward, "[$event.target.value]"),
                        )
                        html.Input(
                            type="number", id="vascular-outward-input",
                            min=("vascular_outward_min",), max=("vascular_outward_max",),
                            step=("vascular_outward_step",), v_model=("vascular_outward_mm",),
                            raw_attrs=['aria-label="脑外扩展（mm）"'],
                            change=(wb.apply_vascular_outward, "[$event.target.value]"),
                        )
                        html.Button(
                            "应用外扩", id="apply-vascular-outward", type="button", classes="quiet",
                            disabled=("vascular_3d_busy",),
                            click=(wb.apply_vascular_outward, "[vascular_outward_mm]"),
                        )
                    with html.Div(
                        classes="vascular-foot",
                        v_if=("has_vascular_3d || has_vascular_search || has_vascular_outward",),
                    ):
                        html.Span(
                            "仅更新 3D 预览；2D 切片叠加与距离分析使用已保存结果。",
                            id="vascular-preview-note",
                            classes="field-label vascular-note",
                            v_if=("has_vascular_search || has_vascular_outward",),
                        )
                        html.Button(
                            "默认/保存结果", id="reset-vascular-threshold", type="button",
                            classes="quiet vascular-reset-btn",
                            disabled=("vascular_3d_busy",),
                            click=wb.reset_vascular_threshold,
                        )


def build_registration_controls(wb):
    with html.Details(classes="scene-drawer registration-controls", id="registration-disclosure"):
        with html.Summary(classes="scene-drawer-summary"):
            html.Span("照片叠加与校准 PnP 配准", classes="drawer-title")
            with html.Span(classes="drawer-meta"):
                html.Span("叠加对齐中", classes="drawer-badge is-active", v_if=("overlay",))
                html.Span("{{ field_label }}", classes="drawer-badge mono", v_if=("field_label",))
                html.Span("PnP 可应用", classes="drawer-badge is-target", v_if=("pnp_can_apply",))
        with html.Div(classes="scene-drawer-body"):
            parameters = "overlay_yaw, overlay_pitch, overlay_roll, overlay_zoom, overlay_x, overlay_y"
            with html.Div(classes="placement-controls"):
                html.Button("{{ overlay ? '退出叠加' : '开启照片叠加' }}", type="button", id="toggle-overlay",
                            click=(wb.change_overlay, f"[!overlay, {parameters}]"))
                html.Button("记录对齐参考点", type="button", v_if=("overlay",), click=wb.mark_overlay_landmark)
                with html.Label():
                    html.Span("术野半径 mm")
                    html.Input(type="number", min=1, max=100, v_model=("field_radius_input", 25))
                html.Button("选术野中心", id="select-field", type="button",
                            click=(wb.start_field_selection, "[field_radius_input]"))
                html.Button("清除术野", type="button", v_if=("field_label",), click=wb.reset_field)
                html.Span("{{ field_label }}", classes="field-label mono", v_if=("field_label",))
            with html.Div(classes="registration-sliders", v_if=("overlay",)):
                for label, model, low, high, step, default in (
                    ("左右转", "overlay_yaw", -65, 65, 1, 0),
                    ("上下转", "overlay_pitch", -65, 65, 1, 0),
                    ("旋转", "overlay_roll", -180, 180, 1, 0),
                    ("缩放", "overlay_zoom", .35, 3, .02, 1),
                    ("水平平移 mm", "overlay_x", -75, 75, 1, 0),
                    ("垂直平移 mm", "overlay_y", -75, 75, 1, 0),
                ):
                    with html.Label():
                        html.Span(f"{label} ({{{{ {model} }}}})")
                        html.Input(type="range", min=low, max=high, step=step, v_model=(model, default),
                                   input=(wb.change_overlay, f"[true, {parameters}]"))
                with html.Label():
                    html.Span("照片透明度")
                    html.Input(type="range", min=0, max=1, step=.01, v_model=("overlay_opacity", .42))
            with html.Div(v_if=("photo_calibrated",), classes="pnp-box"):
                with html.Div(classes="placement-controls"):
                    html.Button("添加拟合地标", id="landmark-fit", type="button",
                                click=(wb.start_landmark, "[false]"))
                    html.Button("添加留出地标", id="landmark-holdout", type="button",
                                click=(wb.start_landmark, "[true]"))
                    html.Button("取消地标", type="button", v_if=("landmark_mode",), click=wb.toggle_edit)
                    html.Button("预览校准 PnP", type="button", id="preview-pnp", click=wb.run_registration)
                    html.Button("应用到当前触点", type="button", id="apply-pnp", click=wb.apply_registration,
                                disabled=("!pnp_can_apply",))
                html.P("{{ registration_summary }}", classes="field-label mono", v_if=("registration_summary",))
                html.P("{{ pnp_candidate }}", classes="field-label mono", v_if=("pnp_candidate",))
                with html.Div(classes="landmark-list", v_if=("landmark_rows.length",)):
                    with html.Div(v_for="row in landmark_rows", key=("row.index",), classes="landmark-row"):
                        html.Span("L{{ row.index + 1 }} · {{ row.pixel }} px · {{ row.xyz }} mm", classes="mono")
                        with html.Label():
                            html.Input(type="checkbox", checked=("row.holdout",),
                                       change=(wb.set_landmark_holdout, "[row.index, $event.target.checked]"))
                            html.Span("留出")
                        html.Button("移除", type="button", classes="quiet", click=(wb.delete_landmark, "[row.index]"))


def build_inspector(wb):
    with html.Div(
        classes="inspector-summary",
        v_show=("left_tab === 'contacts' || left_tab === 'photo'",),
    ):
        with html.Div(classes="inspector-top"):
            with html.Div(classes="selected-block"):
                html.Span("当前触点", classes="field-label")
                html.Strong("{{ selected }}", id="selected-contact", classes="mono")
            with html.Div(classes="edit-controls"):
                html.Button("{{ editing ? '完成标注' : '重新标注' }}", id="edit-contact", type="button",
                            classes="primary-soft", disabled=("adjusting_array",),
                            raw_attrs=[':aria-pressed="editing"'], click=wb.toggle_edit)
        with html.Div(classes="geometry-details"):
            with html.Div(classes="field field-wide"):
                html.Span("三维坐标 · X, Y, Z (mm)", classes="field-label")
                html.Span("{{ detail.xyz?.join(' / ') }}", classes="mono", id="world-coordinates")
            with html.Div(classes="field field-wide"):
                html.Span("所属脑区", classes="field-label")
                with html.Span(classes="anatomy-badge mono", id="point-anatomy"):
                    html.Span(
                        classes="parcellation-swatch",
                        v_if=("detail.anatomy_color",),
                        style=("{ backgroundColor: detail.anatomy_color }",),
                    )
                    html.Span("{{ detail.anatomy || '—' }}")
                    html.Span(
                        " ({{ detail.anatomy_distance_mm }} mm)",
                        classes="anatomy-dist",
                        v_if=("detail.anatomy && detail.anatomy_distance_mm !== '' && detail.anatomy_distance_mm !== null",),
                    )
            with html.Div(classes="field field-wide", v_show=("photos.length > 0",)):
                html.Span("原图像素 · u, v", classes="field-label")
                html.Span("{{ detail.photo }}", classes="mono", id="photo-coordinates")
    with html.Div(
        classes="contacts-pane", id="contacts-pane",
        v_show=("left_tab === 'contacts'",),
    ):
        with html.Div(classes="contact-scroll", id="contact-scroll"):
            with html.Div(
                classes="contact-list",
                v_bind_class=("contact_grid_cols ? 'is-grid' : 'is-fallback'",),
                style=(
                    "contact_grid_cols ? "
                    "{ gridTemplateColumns: 'repeat(' + contact_grid_cols + ', minmax(0, 1fr))', "
                    "'--contact-cols': contact_grid_cols } : {}",
                ),
                raw_attrs=[
                    'role="group"',
                    'aria-label="切换触点"',
                    ':data-array-rows="contact_grid_rows || null"',
                    ':data-array-cols="contact_grid_cols || null"',
                ],
            ):
                html.Button(
                    "{{ contact.name }}", type="button", v_for="contact in contacts",
                    key=("contact.name",), classes="mono contact-chip",
                    id=("'contact-' + contact.name",),
                    v_bind_class=("contact.located ? 'is-located' : 'is-empty'",),
                    raw_attrs=[':aria-pressed="contact.name === selected"'],
                    click=(wb.select, "[contact.name]"),
                )


def build_bottom_tabs(wb):
    has_slices = wb.case.reference_image is not None
    has_replay = wb.recording is not None
    if not (has_slices or has_replay or wb.has_distances or wb.power_table or wb.saved_analyses()):
        return
    with html.Section(classes="analysis-panel tabbed-panel", id="bottom-tools-panel", raw_attrs=['aria-label="核对与分析工具"']):
        with html.Div(classes="tab-bar", role="tablist"):
            if has_slices:
                html.Button(
                    "T1 定位核对", type="button", role="tab", classes="tab-btn",
                    v_bind_class=("active_tab === 'slices' ? 'active' : ''",),
                    click=(wb.set_active_tab, "['slices']"),
                )
            html.Button(
                "空间与功率分析", type="button", role="tab", classes="tab-btn",
                v_if=("has_analysis_tab",),
                v_bind_class=("active_tab === 'analysis' ? 'active' : ''",),
                click=(wb.set_active_tab, "['analysis']"),
            )
            if has_replay:
                html.Button(
                    "原始信号回放", type="button", role="tab", classes="tab-btn",
                    v_bind_class=("active_tab === 'replay' ? 'active' : ''",),
                    click=(wb.set_active_tab, "['replay']"),
                )
        if has_slices:
            with html.Div(v_show=("active_tab === 'slices'",), classes="tab-pane"):
                build_slice_panel(wb)
        with html.Div(v_show=("active_tab === 'analysis'",), v_if=("has_analysis_tab",), classes="tab-pane"):
            build_analysis_controls(wb)
        if has_replay:
            with html.Div(v_show=("active_tab === 'replay'",), classes="tab-pane"):
                build_replay_controls(wb)


def build_analysis_controls(wb):
    with html.Div(classes="placement-controls"):
        if wb.has_distances:
            with html.Label():
                html.Span("距离取样")
                with html.Select(v_model=("distance_sampling", "localization"),
                                 change=(wb.set_analysis_config, "[distance_sampling, peri_mm, distance_kind]")):
                    html.Option("原始定位点", value="localization")
                    html.Option("皮层投影点", value="pial")
            with html.Label():
                html.Span("病灶距离")
                with html.Select(v_model=("distance_kind", "euclidean"),
                                 change=(wb.set_analysis_config, "[distance_sampling, peri_mm, distance_kind]")):
                    html.Option("三维直线", value="euclidean")
                    if wb.has_tumor_mask:
                        html.Option("皮层测地", value="geodesic")
            with html.Label():
                html.Span("瘤周阈值 mm")
                html.Input(type="number", min=0, max=100, v_model=("peri_mm", 5.),
                           change=(wb.set_analysis_config, "[distance_sampling, peri_mm, distance_kind]"))
            html.Button("计算掩膜距离", type="button", id="distances",
                        click=(wb.calculate_distances, "[distance_sampling, peri_mm, distance_kind]"),
                        disabled=("busy_distance",))
        with html.Label(v_if=("power_windows.length",)):
            html.Span("录制片段")
            with html.Select(v_model=("power_window", ""),
                             change=(wb.change_power_view, "[power_window, power_band]")):
                html.Option("{{ window }}", v_for="window in power_windows", key=("window",), value=("window",))
        with html.Label(v_if=("power_windows.length",)):
            html.Span("频段")
            with html.Select(v_model=("power_band", "hfa"),
                             change=(wb.change_power_view, "[power_window, power_band]")):
                html.Option("HFA", value="hfa")
                html.Option("β", value="beta")
        html.Button("导出分析 JSON", type="button", v_if=("power_windows.length",), click=wb.export_power)
        html.Button("导出汇总表 TSV", type="button", id="export-summary-tsv", click=wb.export_summary_tsv)
        with html.Label(v_if=("power_windows.length && scatter_structures.length > 1",)):
            html.Span("散点横轴")
            with html.Select(v_model=("scatter_structure", ""),
                             change=(wb.change_scatter_structure, "[scatter_structure]")):
                html.Option("{{ structure }}", v_for="structure in scatter_structures",
                            key=("structure",), value=("structure",))
    with html.Div(classes="analysis-meta-row"):
        html.Span("配置 {{ analysis_config_id }}", classes="field-label mono")
        html.Span("{{ analysis_state }}", classes="field-label", v_if=("analysis_state",))
        with html.Div(classes="placement-controls", v_if=("analysis_files.length",)):
            with html.Label():
                html.Span("分析历史")
                with html.Select(v_model=("analysis_file", "")):
                    html.Option("{{ item }}", v_for="item in analysis_files", key=("item",), value=("item",))
            html.Button("载入分析版本", type="button", id="load-analysis",
                        click=(wb.restore_analysis, "[analysis_file]"))
    with html.Div(classes="scatter-view", v_if=("scatter.length",)):
        html.H3("{{ scatter_axis }}")
        html.P("{{ scatter_extent }}", classes="field-label mono")
        with html.Div(classes="scatter", raw_attrs=['role="group"', 'aria-label="选取散点触点"']):
            html.Button(
                "{{ point.name }}", type="button", v_for="point in scatter", key=("point.name",),
                style=("{ left: point.left + '%', top: point.top + '%' }",),
                title=("point.label",), raw_attrs=[':aria-pressed="point.name === selected"'],
                click=(wb.select, "[point.name]"),
            )


def build_slice_panel(wb):
    with html.Div(classes="placement-controls"):
        with html.Label(v_if=("slice_spaces.length > 1",)):
            html.Span("浏览空间")
            with html.Select(
                id="slice-space-select",
                v_model=("slice_space", "native_space"),
                change=(wb.change_slice_space, "[$event.target.value]"),
            ):
                html.Option(
                    "{{ sp.label }}", v_for="sp in slice_spaces",
                    key=("sp.id",), value=("sp.id",),
                )
        with html.Label(v_if=("slice_modalities.length",)):
            html.Span("影像模态")
            with html.Select(
                id="slice-modality-select",
                v_model=("slice_modality", "reference"),
                change=(wb.change_slice_modality, "[$event.target.value]"),
            ):
                html.Option(
                    "{{ mod.label }}", v_for="mod in slice_modalities",
                    key=("mod.id",), value=("mod.id",),
                )
        html.Span("{{ slice_modality_source }}", classes="badge", v_if=("slice_modality_source",))
        with html.Label():
            html.Span("窗值下限 low")
            html.Input(
                type="number", id="slice-window-low", step="any", placeholder="自动",
                v_model=("slice_window_low", ""),
            )
        with html.Label():
            html.Span("窗值上限 high")
            html.Input(
                type="number", id="slice-window-high", step="any", placeholder="自动",
                v_model=("slice_window_high", ""),
            )
        html.Button(
            "应用窗值", type="button", id="apply-slice-window", classes="quiet",
            click=(wb.apply_slice_window, "[slice_window_low, slice_window_high]"),
        )
        html.Button(
            "自动窗值", type="button", id="reset-slice-window", classes="quiet",
            click=wb.reset_slice_window,
        )
        html.Button("刷新当前触点三向切片", type="button", id="view-slices", click=wb.show_slices)
        with html.Label(classes="toggle-chip"):
            html.Input(type="checkbox", checked=("auto_slices",),
                       change=(wb.toggle_auto_slices, "[$event.target.checked]"))
            html.Span("切换触点自动更新")
    with html.Div(classes="placement-controls slice-overlays-bar", v_if=("slice_overlay_options.length",)):
        html.Span("辅助掩膜图层：", classes="field-label")
        with html.Label(
            v_for="ov in slice_overlay_options", key=("ov.id",),
            classes="toggle-chip",
        ):
            html.Input(
                type="checkbox",
                checked=("slice_overlays.includes(ov.id)",),
                change=(wb.toggle_slice_overlay, "[ov.id, $event.target.checked]"),
            )
            html.Span("{{ ov.label }}")
    with html.Div(classes="slice-readonly-banner", v_if=("slice_space !== 'native_space'",), role="status"):
        html.Span("当前为 MNI 1 mm 独立只读切片预览模式。三维定位与电极坐标始终保持在个体原始空间（native），不会跨空间移动电极。")
    with html.Div(
        classes="analysis-meta-row",
        v_if=("slice_point_label || slice_cursor_label || slice_window_applied || slice_labels",),
    ):
        html.Span("{{ slice_point_label }}", id="slice-point-label", classes="field-label mono", v_if=("slice_point_label",))
        with html.Span(classes="slice-cursor-group", v_if=("slice_cursor_label",)):
            html.Span(
                "{{ slice_cursor_label }}",
                id="slice-cursor-label",
                classes="slice-cursor-pill mono",
                role="status",
            )
            html.Button(
                "回到当前触点",
                type="button",
                id="reset-slice-cursor",
                classes="quiet slice-cursor-reset",
                v_if=("slice_browsing",),
                title="清除浏览游标并回到当前选中触点 (Home / 0)",
                click=wb.show_slices,
            )
        html.Span("{{ slice_window_applied }}", classes="field-label mono", v_if=("slice_window_applied",))
        html.Span("叠加轮廓：{{ slice_labels }}", classes="field-label", v_if=("slice_labels",))
    with html.Div(classes="slice-browser", id="slice-browser", v_if=("slice_images.length",)):
        with html.Div(classes="slice-browse-bar"):
            html.Span(
                "十字联动浏览：点击或按住拖动任一切面同步更新其余两向 · 聚焦视口可按 ↑↓←→ 微调（Shift ×5，Home/0 回到触点）",
                id="slice-browse-hint",
                classes="slice-browse-hint",
            )
        with html.Div(classes="slices"):
            with html.Div(
                v_for="slice in slice_images",
                key=("slice.label",),
                classes="slice-card",
                raw_attrs=[':data-plane="slice.label"'],
            ):
                with html.Div(classes="slice-card-head"):
                    html.P("{{ slice.label }}", classes="slice-plane-title")
                    html.Span(
                        "{{ slice.label === '矢状' ? 'P ← · → A · S ↑' : "
                        "slice.label === '冠状' ? 'L ← · → R · S ↑' : 'L ← · → R · A ↑' }}",
                        classes="slice-orient-tag mono",
                    )
                with html.Div(
                    classes="slice-viewport",
                    tabindex="0",
                    role="group",
                    raw_attrs=[
                        ":id=\"'slice-viewport-' + slice.key\"",
                        ':data-slice-plane="slice.label"',
                        ':data-slice-key="slice.key"',
                        ':data-slice-space="slice.space || slice_space"',
                        ':data-slice-u="slice.u"',
                        ':data-slice-v="slice.v"',
                        ':data-slice-epoch="slice.epoch"',
                        ':data-slice-client-seq="slice.client_seq"',
                        ':aria-label="slice.label + \'联动切面视口（点击或拖动同步其余两向切面，方向键微调，Home 回到当前触点）\'"',
                        '@pointerdown="window.__ecolocSlicePointerDown($event, slice.label, slice.space || slice_space, trigger)"',
                        '@pointermove="window.__ecolocSlicePointerMove($event, slice.label, slice.space || slice_space, trigger)"',
                        '@pointerup="window.__ecolocSlicePointerEnd($event, slice.label, slice.space || slice_space, trigger, true)"',
                        '@pointercancel="window.__ecolocSlicePointerEnd($event, slice.label, slice.space || slice_space, trigger, false)"',
                        '@lostpointercapture="window.__ecolocSlicePointerEnd($event, slice.label, slice.space || slice_space, trigger, false)"',
                        '@keydown="window.__ecolocSliceKeyDown($event, slice.label, slice.space || slice_space, trigger)"',
                    ],
                ):
                    html.Img(
                        src=(
                            "slice.key === 'sagittal' ? slice_url_sagittal : "
                            "slice.key === 'coronal' ? slice_url_coronal : slice_url_axial",
                        ),
                        alt=("slice.label + '参考影像切片'",),
                        draggable="false",
                        raw_attrs=['@load="window.__ecolocOnSliceImageLoad($event)"'],
                    )
                    with html.Div(classes="slice-image-box", raw_attrs=['aria-hidden="true"']):
                        with html.Div(classes="slice-crosshair"):
                            html.Span(classes="slice-crosshair-arm is-h")
                            html.Span(classes="slice-crosshair-arm is-v")
    html.P("点击「刷新当前触点三向切片」或勾选自动更新，即可查看物理等比例多模态切片、辅助掩膜轮廓与解剖方位标记。",
           classes="field-label", v_else=True)


def build_replay_controls(wb):
    with html.Div(classes="analysis-meta-row"):
        html.Span(f"{wb.recording.identity} · {wb.recording.rate:g} Hz · {wb.recording.duration:.2f} s",
                  classes="field-label mono")
        html.Span("{{ signal_span }}", classes="field-label", id="signal-span")
    with html.Div(classes="placement-controls"):
        for label, field, default in (
            ("起点 s", "signal_start", 0.), ("窗长 s", "signal_length", min(5., wb.recording.duration)),
            ("β 下限", "beta_low", 13.), ("β 上限", "beta_high", 30.),
            ("HFA 下限", "hfa_low", 70.), ("HFA 上限", "hfa_high", 150.),
            ("Welch s", "welch_seconds", 1.), ("工频 Hz", "line_hz", 50.),
        ):
            with html.Label():
                html.Span(label)
                html.Input(type="number", min=0, step=.1, v_model=(field, default))
        with html.Div(classes="preset-group", title="工频陷波快捷预设"):
            html.Button("50Hz", type="button", classes="quiet", click=(wb.set_line_preset, "[50]"))
            html.Button("60Hz", type="button", classes="quiet", click=(wb.set_line_preset, "[60]"))
            html.Button("关", type="button", classes="quiet", click=(wb.set_line_preset, "[0]"))
        with html.Label():
            html.Span("功率单位")
            with html.Select(v_model=("signal_scale", "absolute")):
                html.Option("绝对功率 V²", value="absolute")
                html.Option("相对功率", value="relative")
        values = "signal_start, signal_length, beta_low, beta_high, hfa_low, hfa_high, welch_seconds, line_hz, signal_scale"
        html.Button("计算当前片段", type="button", id="run-signal", disabled=("!signal_mapped || signal_busy || signal_playing",),
                    click=(wb.signal_action, f"[false, {values}]"))
        html.Button("{{ signal_playing ? '暂停回放' : '逐秒回放' }}", type="button", id="replay-signal",
                    disabled=("!signal_mapped || (signal_busy && !signal_playing)",),
                    click=(wb.signal_action, f"[true, {values}]"))
    html.P("{{ signal_status }}", classes="field-label mono", id="signal-status")
