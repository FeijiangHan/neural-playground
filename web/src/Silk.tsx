import { useEffect, useRef } from "react"

// Brand artwork. There are no model measurements on the landing page.
export function Silk() {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const el = ref.current
    const ctx = el?.getContext("2d")
    if (!el || !ctx) return
    const motion = matchMedia("(prefers-reduced-motion: reduce)")
    const { sin, cos, PI } = Math
    let raf = 0,
      last = 0,
      active = true
    const palette = [
      [4, 92, 234],
      [13, 220, 210],
      [54, 136, 255],
      [118, 64, 255],
      [210, 89, 249],
      [64, 93, 249],
      [13, 169, 211],
    ]
    const color = (k: number) => {
      const seg = Math.floor(k) % 7,
        m = k % 1
      return (
        "rgb(" +
        palette[seg].map((x, i) => Math.round(x * (1 - m) + palette[(seg + 1) % 7][i] * m)).join(",") +
        ")"
      )
    }
    const count = 150,
      width = 62
    const strips = Array.from({ length: count + 1 }, () => new Float32Array((width + 1) * 3))
    function paint(t: number) {
      const ctx2 = ctx!
      const ratio = Math.max(1, Math.min(devicePixelRatio, 2))
      if (el!.width !== Math.round(360 * ratio)) {
        el!.width = Math.round(360 * ratio)
        el!.height = Math.round(184 * ratio)
      }
      ctx2.setTransform(ratio, 0, 0, ratio, 0, 0)
      ctx2.clearRect(0, 0, 360, 184)
      const tilt = 0.52 + 0.09 * cos(t * 0.65)
      for (let i = 0; i <= count; i++) {
        const a = (2 * PI * i) / count
        const plate = strips[i]
        const bend = 2 * a + t * 0.26 + 0.15
        for (let j = 0; j <= width; j++) {
          const s = (j / width) * 2 - 1
          const twist = bend + s * 0.68
          const r = 40 * s
          const x = 105 * cos(a) + r * cos(a) * cos(twist)
          const y = 44 * sin(2 * a + 0.3 * cos(t * 0.65)) + r * sin(twist)
          const z = 52 * sin(a) + r * sin(a) * cos(twist)
          const f = 480 / (480 + z)
          plate[3 * j] = 180 + f * (x * cos(0.06) - y * sin(0.06))
          plate[3 * j + 1] = 91 + f * (y * cos(tilt) - z * sin(tilt) * 0.19 + x * 0.06)
          plate[3 * j + 2] = z
        }
      }
      const faces = strips
        .slice(0, -1)
        .map((p, i) => ({ p, i, z: p[width * 1.5 + 2] }))
        .sort((a, b) => b.z - a.z)
      ctx2.lineWidth = 0.92
      for (const { p, i } of faces) {
        const q = strips[i + 1]
        const k = ((i / count) * 7 + t * 0.085) % 7
        ctx2.globalAlpha = 0.16
        const g = ctx2.createLinearGradient(p[0], p[1], p[width * 3], p[width * 3 + 1])
        g.addColorStop(0, color(k))
        g.addColorStop(0.67, color(k + 1))
        g.addColorStop(1, color(k + 2))
        ctx2.fillStyle = g
        ctx2.beginPath()
        for (let j = 0; j <= width; j += 4) ctx2.lineTo(p[3 * j], p[3 * j + 1])
        ctx2.lineTo(p[width * 3], p[width * 3 + 1])
        ctx2.lineTo(q[width * 3], q[width * 3 + 1])
        for (let j = 60; j >= 0; j -= 4) ctx2.lineTo(q[3 * j], q[3 * j + 1])
        ctx2.fill()
        ctx2.strokeStyle = g
        ctx2.globalAlpha = 0.74
        ctx2.beginPath()
        for (let j = 0; j <= width; j += 2) {
          ctx2.moveTo(p[j * 3], p[j * 3 + 1])
          ctx2.lineTo(q[j * 3], q[j * 3 + 1])
        }
        ctx2.stroke()
      }
    }
    function loop(now: number) {
      if (now - last > 40) {
        last = now
        paint(now / 1000)
      }
      if (active && !motion.matches) raf = requestAnimationFrame(loop)
    }
    function start() {
      cancelAnimationFrame(raf)
      paint(0)
      if (active && !motion.matches) raf = requestAnimationFrame(loop)
    }
    const observer = new IntersectionObserver((items) => {
      active = items[0].isIntersecting
      start()
    })
    observer.observe(el)
    motion.addEventListener("change", start)
    start()
    return () => {
      cancelAnimationFrame(raf)
      observer.disconnect()
      motion.removeEventListener("change", start)
    }
  }, [])
  return <canvas className="silk" ref={ref} aria-hidden="true" />
}
