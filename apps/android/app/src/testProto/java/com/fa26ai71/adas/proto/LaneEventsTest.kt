package com.fa26ai71.adas.proto

import com.fa26ai71.adas.marking.MarkDecision
import com.fa26ai71.adas.teach.Pt
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/**
 * Synthetic JVM tests for crossing_v1, including fixture parity with Python
 * `_MultiBoundaryTracker` (`lane_events_sequences_v1.json`).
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
        val g = LaneEventsGeom.projectImagePointsToGround(listOf(640.0 to 560.0), simpleCam()).single()
        assertEquals(6.0, g.first, 1e-9)
        assertEquals(0.0, g.second, 1e-9)
        assertEquals(0.0, g.third, 1e-9)
    }

    @Test
    fun groundProjectionMatchesPythonFixtures() {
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
        fun frame(tMs: Long, yLeft: Double): FrameLaneEvents {
            val left = (4..14).map { x -> Pt(uFromGround(cam, x.toDouble(), yLeft), vFromGround(cam, x.toDouble(), yLeft)) }
            val right = (4..14).map { x -> Pt(uFromGround(cam, x.toDouble(), -1.8), vFromGround(cam, x.toDouble(), -1.8)) }
            return eng.update(tMs * 1_000_000L, listOf(left, right), 1280, 720, null, null, 0, 1)
        }
        val a = frame(0, 1.05)
        assertEquals("NEAR_LEFT", a.rawState)
        assertNull(a.heldState)
        val b = frame(200, 1.05)
        assertNull(b.heldState)
        val c = frame(350, 1.05)
        assertEquals("NEAR_LEFT", c.heldState)
    }

    @Test
    fun laneChangeLeftPersistsHalfSecond() {
        val cam = simpleCam()
        val eng = LaneEventEngine(cam)
        val broken = MarkDecision("broken", "single", "white", null, 0.9)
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
        assertTrue(last!!.events.any { it.kind == "LANE_CHANGE_LEFT" && it.side == "left" && it.trackId > 0 })
    }

    @Test
    fun laneChangeRightAndFlickerIgnored() {
        val cam = simpleCam()
        val eng = LaneEventEngine(cam)
        val broken = MarkDecision("broken", "single", "white", null, 0.9)
        val seq = listOf(
            0L to -1.0,
            100L to -0.5,
            200L to 0.3,
            250L to -0.4,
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
        assertEquals("VIOLATION_SOLID", LaneEventsGeom.severity(MarkDecision("mixed", "single", "white", null, 1.0)))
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

    @Test
    fun replayLaneEventsSequencesFixtureMatchesPython() {
        val text = javaClass.classLoader!!
            .getResourceAsStream("lane_events_sequences_v1.json")!!
            .bufferedReader()
            .readText()
        val root = JSONObject(text)
        assertEquals("lane_events_sequences_v1", root.getString("schema"))
        val cam = cameraFromJson(root.getJSONObject("camera_profile"))
        val sequences = root.getJSONArray("sequences")
        for (si in 0 until sequences.length()) {
            val seq = sequences.getJSONObject(si)
            val name = seq.getString("name")
            val eng = LaneEventEngine(cam)
            val frames = seq.getJSONArray("frames")
            for (fi in 0 until frames.length()) {
                val frame = frames.getJSONObject(fi)
                val tNs = frame.getLong("t_ns")
                val lanesJson = frame.getJSONArray("lanes")
                val lanes = ArrayList<List<Pt>>()
                for (li in 0 until lanesJson.length()) {
                    val ptsArr = lanesJson.getJSONObject(li).getJSONArray("pts")
                    val pts = ArrayList<Pt>(ptsArr.length())
                    for (pi in 0 until ptsArr.length()) {
                        val p = ptsArr.getJSONArray(pi)
                        pts += Pt(p.getDouble(0), p.getDouble(1))
                    }
                    lanes += pts
                }
                val markL = markFromJson(frame.optJSONObject("marking_left"))
                val markR = markFromJson(frame.optJSONObject("marking_right"))
                val egoL = frame.getInt("ego_left_idx")
                val egoR = frame.getInt("ego_right_idx")
                val out = eng.update(tNs, lanes, cam.imageWidth, cam.imageHeight, markL, markR, egoL, egoR)
                val exp = frame.getJSONObject("expected")
                assertSide("left", name, fi, exp.getJSONObject("left"), out.marginLeftM, out.leftFit)
                assertSide("right", name, fi, exp.getJSONObject("right"), out.marginRightM, out.rightFit)
                val expState = if (exp.isNull("position_state")) null else exp.getString("position_state")
                assertEquals("$name[$fi] position_state", expState, out.heldState)
                val expEvents = exp.getJSONArray("events")
                assertEquals("$name[$fi] event count", expEvents.length(), out.events.size)
                for (ei in 0 until expEvents.length()) {
                    val ee = expEvents.getJSONObject(ei)
                    val ae = out.events[ei]
                    assertEquals("$name[$fi].e$ei type", ee.getString("type"), ae.kind)
                    assertEquals("$name[$fi].e$ei timestamp_ns", ee.getLong("timestamp_ns"), ae.tNs)
                    assertEquals("$name[$fi].e$ei severity", ee.getString("severity"), ae.severity)
                    assertEquals("$name[$fi].e$ei side", ee.getString("side"), ae.side)
                    assertEquals("$name[$fi].e$ei track_id", ee.getInt("track_id"), ae.trackId)
                    assertEquals("$name[$fi].e$ei emitted_ns", ee.getLong("emitted_ns"), ae.emittedNs)
                }
            }
        }
    }

    private fun assertSide(
        side: String,
        seq: String,
        fi: Int,
        exp: JSONObject,
        margin: Double?,
        fit: BoundaryFit?,
    ) {
        val label = "$seq[$fi].$side"
        if (exp.isNull("margin_m")) {
            assertNull("$label margin_m", margin)
        } else {
            assertNotNull("$label margin_m", margin)
            assertEquals("$label margin_m", exp.getDouble("margin_m"), margin!!, 1e-6)
        }
        if (exp.isNull("boundary_y")) {
            assertNull("$label boundary_y", fit)
        } else {
            assertNotNull("$label boundary_y", fit)
            assertEquals("$label boundary_y", exp.getDouble("boundary_y"), fit!!.yAt5m, 1e-6)
        }
        if (exp.isNull("fit_n")) {
            // no fit_n expected
        } else {
            assertNotNull("$label fit_n", fit)
            assertEquals("$label fit_n", exp.getInt("fit_n"), fit!!.nPoints)
        }
    }

    private fun cameraFromJson(o: JSONObject): CameraProfile {
        val dist = o.getJSONArray("distortion_coefficients")
        return CameraProfile(
            cameraId = o.getString("camera_id"),
            imageWidth = o.getInt("image_width"),
            imageHeight = o.getInt("image_height"),
            fx = o.getDouble("fx"),
            fy = o.getDouble("fy"),
            cx = o.getDouble("cx"),
            cy = o.getDouble("cy"),
            distortionCoefficients = DoubleArray(dist.length()) { dist.getDouble(it) },
            cameraHeightM = o.getDouble("camera_height_m"),
            cameraPitchDeg = o.getDouble("camera_pitch_deg"),
            cameraYawDeg = o.getDouble("camera_yaw_deg"),
            cameraRollDeg = o.getDouble("camera_roll_deg"),
            cameraOffsetFromVehicleCenterM = o.getDouble("camera_offset_from_vehicle_center_m"),
            calibrationMethod = o.getString("calibration_method"),
            calibrationError = o.getDouble("calibration_error"),
        )
    }

    private fun markFromJson(o: JSONObject?): MarkDecision? {
        if (o == null || o.length() == 0) return null
        fun str(key: String): String? =
            if (!o.has(key) || o.isNull(key)) null else o.getString(key)
        return MarkDecision(
            type = str("type"),
            multiplicity = str("multiplicity"),
            color = str("color"),
            reason = null,
            confidence = null,
        )
    }

    /** Inverse of zero-attitude projection for synthetic polylines on ground plane. */
    private fun uFromGround(cam: CameraProfile, x: Double, y: Double): Double {
        require(abs(cam.cameraPitchDeg) < 1e-9 && abs(cam.cameraYawDeg) < 1e-9 && abs(cam.cameraRollDeg) < 1e-9)
        val camX = -y / x
        return cam.cx + cam.fx * camX
    }

    private fun vFromGround(cam: CameraProfile, x: Double, y: Double): Double {
        require(abs(cam.cameraPitchDeg) < 1e-9 && abs(cam.cameraYawDeg) < 1e-9 && abs(cam.cameraRollDeg) < 1e-9)
        val camY = cam.cameraHeightM / x
        return cam.cy + cam.fy * camY
    }
}
