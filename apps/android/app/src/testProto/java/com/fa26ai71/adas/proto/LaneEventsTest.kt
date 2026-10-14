package com.fa26ai71.adas.proto

import com.fa26ai71.adas.marking.MarkDecision
import com.fa26ai71.adas.teach.Pt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/**
 * Synthetic JVM tests for crossing_v1. Ground cases pasted from Python
 * `adas_baselines.lane.intrusion.project_image_points_to_ground` (wt_cursor_proto).
 */
class LaneEventsTest {

    private fun simpleCam(
        pitch: Double = 0.0,
        yaw: Double = 0.0,
        roll: Double = 0.0,
        fx: Double = 800.0,
        fy: Double = 800.0,
        cx: Double = 640.0,
        cy: Double = 360.0,
        h: Double = 1.5,
    ) = CameraProfile(
        cameraId = "test",
        imageWidth = 1280,
        imageHeight = 720,
        fx = fx,
        fy = fy,
        cx = cx,
        cy = cy,
        distortionCoefficients = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0),
        cameraHeightM = h,
        cameraPitchDeg = pitch,
        cameraYawDeg = yaw,
        cameraRollDeg = roll,
        cameraOffsetFromVehicleCenterM = 0.0,
        calibrationMethod = "test",
        calibrationError = 0.0,
    )

    @Test
    fun groundProjectionHandComputedZeroAttitude() {
        // camera_ray=(0, 0.25, 1) → base_vehicle=(1,0,-0.25) → scale=6 → (6,0,0)
        val g = LaneEventsGeom.projectImagePointsToGround(listOf(640.0 to 560.0), simpleCam()).single()
        assertEquals(6.0, g.first, 1e-9)
        assertEquals(0.0, g.second, 1e-9)
        assertEquals(0.0, g.third, 1e-9)
    }

    @Test
    fun groundProjectionMatchesPythonFixtures() {
        // Generated 2026-10-14 from Python formula with the profile below (source: intrusion.py).
        val cam = simpleCam(
            pitch = 2.6, yaw = 4.18, roll = 1.33,
            fx = 850.0, fy = 850.0,
        )
        val cases = listOf(
            Triple(640.0, 600.0, Triple(4.504659710583, 0.359331237976, 0.0)),
            Triple(500.0, 650.0, Triple(3.800154224422, 0.956718685414, 0.0)),
            Triple(780.0, 620.0, Triple(4.203053084913, -0.360978011126, 0.0)),
            Triple(640.0, 500.0, Triple(7.066200556930, 0.543828091425, 0.0)),
            Triple(400.0, 700.0, Triple(3.276088592264, 1.239913868067, 0.0)),
        )
        for ((u, v, exp) in cases) {
            val g = LaneEventsGeom.projectImagePointsToGround(listOf(u to v), cam).single()
            assertEquals("x@$u,$v", exp.first, g.first, 1e-9)
            assertEquals("y@$u,$v", exp.second, g.second, 1e-9)
            assertEquals("z@$u,$v", exp.third, g.third, 1e-9)
        }
    }

    @Test
    fun boundaryFitLeastSquares() {
        // y = 1.8 - 0.02 x  → at x=5, y=1.7
        val pts = (4..15).map { x -> x.toDouble() to (1.8 - 0.02 * x) }
        val fit = LaneEventsGeom.fitBoundary(pts)!!
        assertEquals(1.7, fit.yAt5m, 1e-9)
        assertEquals(-0.02, fit.slope, 1e-9)
        assertEquals(12, fit.nPoints)
        assertNull(LaneEventsGeom.fitBoundary(listOf(5.0 to 1.0, 6.0 to 1.1)))
    }

    @Test
    fun hysteresisRequiresHold() {
        val cam = simpleCam()
        val eng = LaneEventEngine(cam)
        // Synthetic left boundary at y≈1.05 → margin=0.15 → NEAR_LEFT; need hold 0.3s.
        fun frame(tMs: Long, yLeft: Double): FrameLaneEvents {
            val left = (4..14).map { x -> Pt(uFromGround(cam, x.toDouble(), yLeft), vFromGround(cam, x.toDouble(), yLeft)) }
            val right = (4..14).map { x -> Pt(uFromGround(cam, x.toDouble(), -1.8), vFromGround(cam, x.toDouble(), -1.8)) }
            return eng.update(tMs * 1_000_000L, listOf(left, right), 1280, 720, null, null, 0, 1)
        }
        val a = frame(0, 1.05)
        assertEquals("NEAR_LEFT", a.rawState)
        assertEquals("CENTERED", a.heldState)
        val b = frame(200, 1.05)
        assertEquals("CENTERED", b.heldState)
        val c = frame(350, 1.05)
        assertEquals("NEAR_LEFT", c.heldState)
    }

    @Test
    fun laneChangeLeftPersistsHalfSecond() {
        val cam = simpleCam()
        val eng = LaneEventEngine(cam)
        val broken = MarkDecision("broken", "single", "white", null, 0.9)
        // Sweep left boundary y: +1.0 → -1.0; sign change at t=300 ms; emit after +0.5 s.
        val times = listOf(0L, 100L, 200L, 300L, 400L, 500L, 600L, 700L, 800L, 900L)
        val ys = listOf(1.0, 0.8, 0.4, -0.2, -0.5, -0.8, -1.0, -1.0, -1.0, -1.0)
        var last: FrameLaneEvents? = null
        for (i in times.indices) {
            val yL = ys[i]
            val left = (4..14).map { x -> Pt(uFromGround(cam, x.toDouble(), yL), vFromGround(cam, x.toDouble(), yL)) }
            val right = (4..14).map { x -> Pt(uFromGround(cam, x.toDouble(), -1.8), vFromGround(cam, x.toDouble(), -1.8)) }
            last = eng.update(times[i] * 1_000_000L, listOf(left, right), 1280, 720, broken, broken, 0, 1)
            if (last.events.any { it.kind == "LANE_CHANGE_LEFT" }) break
        }
        assertNotNull(last)
        assertTrue(last!!.events.any { it.kind == "LANE_CHANGE_LEFT" && it.side == "left" })
    }

    @Test
    fun laneChangeRightAndFlickerIgnored() {
        val cam = simpleCam()
        val eng = LaneEventEngine(cam)
        val broken = MarkDecision("broken", "single", "white", null, 0.9)
        // Flicker: cross then reverse within <0.5s
        val seq = listOf(
            0L to -1.0,
            100L to -0.5,
            200L to 0.3,
            250L to -0.4, // reverse before persist
            400L to -0.5,
        )
        var saw = false
        for ((t, yR) in seq) {
            val left = (4..14).map { x -> Pt(uFromGround(cam, x.toDouble(), 1.8), vFromGround(cam, x.toDouble(), 1.8)) }
            val right = (4..14).map { x -> Pt(uFromGround(cam, x.toDouble(), yR), vFromGround(cam, x.toDouble(), yR)) }
            val f = eng.update(t * 1_000_000L, listOf(left, right), 1280, 720, broken, broken, 0, 1)
            if (f.events.isNotEmpty()) saw = true
        }
        assertTrue(!saw)

        // Real right LC
        eng.reset()
        val times = listOf(0L, 100L, 200L, 300L, 400L, 500L, 600L, 700L, 800L, 900L)
        val ys = listOf(-1.0, -0.8, -0.4, 0.2, 0.5, 0.8, 1.0, 1.0, 1.0, 1.0)
        var last: FrameLaneEvents? = null
        for (i in times.indices) {
            val yR = ys[i]
            val left = (4..14).map { x -> Pt(uFromGround(cam, x.toDouble(), 1.8), vFromGround(cam, x.toDouble(), 1.8)) }
            val right = (4..14).map { x -> Pt(uFromGround(cam, x.toDouble(), yR), vFromGround(cam, x.toDouble(), yR)) }
            last = eng.update(times[i] * 1_000_000L, listOf(left, right), 1280, 720, broken, broken, 0, 1)
            if (last.events.any { it.kind == "LANE_CHANGE_RIGHT" }) break
        }
        assertTrue(last!!.events.any { it.kind == "LANE_CHANGE_RIGHT" })
    }

    @Test
    fun severityMapping() {
        assertEquals("VIOLATION_SOLID", LaneEventsGeom.severity(MarkDecision("solid", "single", "white", null, 1.0)))
        assertEquals("VIOLATION_SOLID", LaneEventsGeom.severity(MarkDecision("broken", "double", "yellow", null, 1.0)))
        assertEquals("LANE_CHANGE", LaneEventsGeom.severity(MarkDecision("broken", "single", "white", null, 1.0)))
        assertEquals("CROSSING_UNKNOWN_MARKING", LaneEventsGeom.severity(null))
        assertEquals("CROSSING_UNKNOWN_MARKING", LaneEventsGeom.severity(MarkDecision(null, null, null, "NO", null)))
    }

    @Test
    fun benchManifestParsesLaneEventsAndCameraProfile() {
        val json = """
            {"set":"le_demo","camera_profile":{
              "camera_id":"a73_test","image_width":1280,"image_height":720,
              "fx":850,"fy":850,"cx":640,"cy":360,
              "distortion_coefficients":[0,0,0,0,0],
              "camera_height_m":1.5,"camera_pitch_deg":2.6,"camera_yaw_deg":4.18,"camera_roll_deg":1.33,
              "camera_offset_from_vehicle_center_m":0,"calibration_method":"t","calibration_error":0
            },"items":[
              {"id":"f0","file":"f0.jpg","t_ms":0,"tasks":["lane_events"]},
              {"id":"f1","file":"f1.jpg","t_ms":100,"tasks":["lane_events"]}
            ]}
        """.trimIndent()
        val m = BenchManifest.parse(json)
        assertEquals("le_demo", m.set)
        assertNotNull(m.cameraProfile)
        assertEquals(850.0, m.cameraProfile!!.fx, 1e-9)
        assertEquals(2, m.items.size)
        assertEquals(BenchTask.LANE_EVENTS, m.items[0].tasks.single())
        assertEquals(0L, m.items[0].tMs)
        assertEquals(100L, m.items[1].tMs)
        val scaled = m.cameraProfile!!.scaledToFrame(1920, 1080)
        assertEquals(850.0 * 1920 / 1280, scaled.fx, 1e-9)
    }

    /** Inverse of zero-attitude projection for synthetic polylines on ground plane. */
    private fun uFromGround(cam: CameraProfile, x: Double, y: Double): Double {
        // With zero attitude: base=(1,0,-(v-cy)/fy) roughly; invert: camera_ray from vehicle.
        // scale = x / 1 (dx=1), z_cam related: scale = -h/dz → dz=-h/x
        // base_vehicle=(dx,dy,dz)=(x/scale related)... simpler: use forward projection search.
        // For zero attitude: ground (X,Y) → scale=X (offset 0), dy=Y/X, camera_ray y = -dy? 
        // base=(1, -cam_x, -cam_y), dx=1 → scale=X, Y=scale*dy → dy=Y/X
        // cam_x = -dy = -Y/X; cam_y = -dz = h/X
        // u = cx + fx*cam_x; v = cy + fy*cam_y
        require(abs(cam.cameraPitchDeg) < 1e-9 && abs(cam.cameraYawDeg) < 1e-9 && abs(cam.cameraRollDeg) < 1e-9)
        val camX = -y / x
        val camY = cam.cameraHeightM / x
        return cam.cx + cam.fx * camX
    }

    private fun vFromGround(cam: CameraProfile, x: Double, y: Double): Double {
        require(abs(cam.cameraPitchDeg) < 1e-9 && abs(cam.cameraYawDeg) < 1e-9 && abs(cam.cameraRollDeg) < 1e-9)
        val camY = cam.cameraHeightM / x
        return cam.cy + cam.fy * camY
    }
}
