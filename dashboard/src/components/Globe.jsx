// Wireframe globe with live event pins (three.js).
import { useEffect, useRef } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'

const R = 1
const REGION_CENTROIDS = {
  TW: [23.7, 121.0], JP: [36.2, 138.3], CN: [35.9, 104.2], KR: [36.5, 127.9],
  PH: [12.9, 121.8], IN: [21.0, 78.0], US: [39.8, -98.6], 'US-CA': [37.2, -119.4],
  EU: [50.1, 9.7], BR: [-14.2, -51.9], RU: [61.5, 105.3], GLOBAL: [0, 0],
}

function severityColor(sev) {
  // green -> amber -> red
  const t = Math.max(0, Math.min(1, sev))
  const hue = 0.33 * (1 - t)
  return new THREE.Color().setHSL(hue, 0.85, 0.55)
}

function toVec3(lat, lon, radius) {
  const phi = ((90 - lat) * Math.PI) / 180
  const theta = ((lon + 180) * Math.PI) / 180
  return new THREE.Vector3(
    -radius * Math.sin(phi) * Math.cos(theta),
    radius * Math.cos(phi),
    radius * Math.sin(phi) * Math.sin(theta),
  )
}

export default function Globe({ events = [], selectedId = null, onSelect }) {
  const mountRef = useRef(null)
  const pinsRef = useRef(null)      // THREE.Points rebuilt per events change
  const sceneRef = useRef(null)

  useEffect(() => {
    const mount = mountRef.current
    const scene = new THREE.Scene()
    sceneRef.current = scene

    const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100)
    camera.position.set(0, 0.6, 3)

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    mount.appendChild(renderer.domElement)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.autoRotate = true
    controls.autoRotateSpeed = 0.6
    controls.enablePan = false

    scene.add(new THREE.AmbientLight(0xffffff, 0.9))

    // globe body: dark sphere + wireframe overlay
    const body = new THREE.Mesh(
      new THREE.SphereGeometry(R * 0.985, 48, 48),
      new THREE.MeshBasicMaterial({ color: 0x0b1220 }),
    )
    const wire = new THREE.Mesh(
      new THREE.SphereGeometry(R, 36, 24),
      new THREE.MeshBasicMaterial({
        color: 0x2f81f7, wireframe: true, transparent: true, opacity: 0.18,
      }),
    )
    scene.add(body, wire)

    // graticule ring for a little character
    const equator = new THREE.Mesh(
      new THREE.TorusGeometry(R * 1.02, 0.002, 8, 128),
      new THREE.MeshBasicMaterial({ color: 0x2f81f7, transparent: true, opacity: 0.25 }),
    )
    equator.rotation.x = Math.PI / 2
    scene.add(equator)

    // raycast picking on pins
    const raycaster = new THREE.Raycaster()
    const pointer = new THREE.Vector2()
    let downAt = null
    const onPointerDown = (e) => { downAt = [e.clientX, e.clientY] }
    const onPointerUp = (e) => {
      if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4) return
      const rect = renderer.domElement.getBoundingClientRect()
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1
      raycaster.setFromCamera(pointer, camera)
      const pins = pinsRef.current
      if (!pins) return
      const hit = raycaster.intersectObject(pins)[0]
      if (hit && onSelect) onSelect(events[hit.index])
    }
    renderer.domElement.addEventListener('pointerdown', onPointerDown)
    renderer.domElement.addEventListener('pointerup', onPointerUp)

    const resize = () => {
      const { clientWidth: w, clientHeight: h } = mount
      if (!w || !h) return
      renderer.setSize(w, h, false)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
    }
    resize()
    window.addEventListener('resize', resize)

    let raf
    const animate = () => {
      raf = requestAnimationFrame(animate)
      controls.update()
      renderer.render(scene, camera)
    }
    animate()

    return () => {
      cancelAnimationFrame(raf)
      window.removeEventListener('resize', resize)
      renderer.domElement.removeEventListener('pointerdown', onPointerDown)
      renderer.domElement.removeEventListener('pointerup', onPointerUp)
      controls.dispose()
      renderer.dispose()
      mount.removeChild(renderer.domElement)
      pinsRef.current = null
      sceneRef.current = null
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // rebuild pins whenever events change
  useEffect(() => {
    const scene = sceneRef.current
    if (!scene) return
    if (pinsRef.current) {
      scene.remove(pinsRef.current)
      pinsRef.current.geometry.dispose()
      pinsRef.current.material.dispose()
      pinsRef.current = null
    }
    const located = events.filter((e) => e.geo && e.geo.lat != null && e.geo.lon != null)
    if (!located.length) return

    const positions = new Float32Array(located.length * 3)
    const colors = new Float32Array(located.length * 3)
    located.forEach((e, i) => {
      const v = toVec3(e.geo.lat, e.geo.lon, R * 1.01)
      positions.set([v.x, v.y, v.z], i * 3)
      colors.set(severityColor(e.severity ?? 0.2).toArray(), i * 3)
    })
    const geometry = new THREE.BufferGeometry()
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3))
    const pins = new THREE.Points(
      geometry,
      new THREE.PointsMaterial({ size: 0.055, vertexColors: true, sizeAttenuation: true }),
    )
    scene.add(pins)
    pinsRef.current = pins
  }, [events])

  return <div className="globe" ref={mountRef} aria-label="event globe" />
}

export { REGION_CENTROIDS, toVec3 }
