package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class BenchManifestTest {
    @Test
    fun parsesValidManifest() {
        val m = BenchManifest.parse(
            """
            {"set":"bdd_val","items":[
              {"id":"b1","file":"img/b1.jpg","tasks":["object"]},
              {"id":"c1","file":"img/c1.jpg","tasks":["lane_clrnet","lane_ufld"]},
              {"id":"k1","file":"img/k1.png","tasks":["range"],"fy":721.54,
               "range_boxes":[{"cls":"car","x1":10,"y1":20,"x2":110,"y2":90}]}
            ]}
            """.trimIndent(),
        )
        assertEquals("bdd_val", m.set)
        assertEquals(3, m.items.size)
        assertEquals(listOf(BenchTask.OBJECT), m.items[0].tasks)
        assertEquals(listOf(BenchTask.LANE_CLRNET, BenchTask.LANE_UFLD), m.items[1].tasks)
        assertEquals(BenchTask.RANGE, m.items[2].tasks.single())
        assertEquals(721.54, m.items[2].fy!!, 1e-6)
        assertEquals("car", m.items[2].rangeBoxes.single().cls)
    }

    @Test
    fun parsesVtypeAndExtras() {
        val m = BenchManifest.parse(
            """
            {"set":"vt","items":[
              {"id":"v1","file":"img/v1.jpg","tasks":["vtype"],"fy":700.0,
               "vt_boxes":[{"cls":"car","x1":1,"y1":2,"x2":100,"y2":90}]}
            ]}
            """.trimIndent(),
        )
        assertEquals(BenchTask.VTYPE, m.items.single().tasks.single())
        assertEquals("car", m.items.single().vtBoxes.single().cls)

        val extras = BenchExtras.parse("0.25", "cv2", "gate:0.3", "1", "fp32")
        assertEquals(0.25f, extras.conf, 1e-6f)
        assertEquals(300, extras.maxBoxes)
        assertEquals("cv2", extras.toHeaderJson().getString("resize"))
        assertEquals("gate:0.3", extras.toHeaderJson().getString("ufld_decode"))
        assertEquals(1, extras.toHeaderJson().getInt("dump_logits"))
    }

    @Test
    fun parsesLaneEventsWithCameraProfile() {
        val m = BenchManifest.parse(
            """
            {"set":"le","camera_profile":{
              "camera_id":"c","image_width":1280,"image_height":720,
              "fx":1,"fy":1,"cx":1,"cy":1,"distortion_coefficients":[0,0,0,0,0],
              "camera_height_m":1.5,"camera_pitch_deg":0,"camera_yaw_deg":0,"camera_roll_deg":0,
              "camera_offset_from_vehicle_center_m":0,"calibration_method":"t","calibration_error":0
            },"items":[{"id":"a","file":"f.jpg","t_ms":10,"tasks":["lane_events"]}]}
            """.trimIndent(),
        )
        assertEquals(BenchTask.LANE_EVENTS, m.items.single().tasks.single())
        assertEquals(10L, m.items.single().tMs)
        assertEquals("c", m.cameraProfile!!.cameraId)
    }

    @Test
    fun rejectsUnknownTask() {
        try {
            BenchManifest.parse(
                """{"set":"s","items":[{"id":"a","file":"f.jpg","tasks":["depth"]}]}""",
            )
            fail("expected unknown task")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("unknown task"))
        }
    }

    @Test
    fun rejectsMissingFields() {
        try {
            BenchManifest.parse("""{"items":[{"id":"a","file":"f.jpg","tasks":["object"]}]}""")
            fail("expected missing set")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("set"))
        }
        try {
            BenchManifest.parse("""{"set":"s","items":[{"id":"a","tasks":["object"]}]}""")
            fail("expected missing file")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("file"))
        }
        try {
            BenchManifest.parse(
                """{"set":"s","items":[{"id":"a","file":"f.jpg","tasks":["range"],"fy":1.0}]}""",
            )
            fail("expected range_boxes")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("range_boxes"))
        }
        // empty range_boxes (no eligible GT box in the image) is valid
        val empty = BenchManifest.parse(
            """{"set":"s","items":[{"id":"a","file":"f.png","tasks":["range"],"fy":721.5,"range_boxes":[]}]}""",
        )
        assertTrue(empty.items.single().rangeBoxes.isEmpty())
    }
}
