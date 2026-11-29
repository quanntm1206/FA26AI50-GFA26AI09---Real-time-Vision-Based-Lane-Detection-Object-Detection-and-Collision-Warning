package com.fa26ai71.adas.proto

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

/**
 * app_fps_protocol_v1 amendment 29: [ByteTrackLite] against Ultralytics 8.4.171 BYTETracker (golden from scripts/phone/make_bytetrack_golden.py,
 * three phone KITTI runs: per frame the detections and the id BYTETracker outputs for each, -1 = not output), plus unit tests of the tracker,
 * the assignment and the `tracker` extra of [FpsConfig].
 */
class ByteTrackLiteGoldenTest {
    private val golden = JSONObject(javaClass.classLoader!!.getResource("bytetrack_golden.json")!!.readText())

    /**
     * Share of rows on which Kotlin and the golden agree. A row agrees when the "ByteTrack id or not output" flags match and, for rows both
     * output, the pair (golden id, kotlin id) is the dominant pair of both ids over the whole sequence: the id partition is the same, whatever
     * the numbers are.
     */
    private fun agreement(g: List<Int>, k: List<Int>): Double {
        val count = HashMap<Pair<Int, Int>, Int>()
        for (r in g.indices) if (g[r] >= 0 && k[r] < ByteTrackLite.FRESH_ID_BASE) {
            val key = g[r] to k[r]
            count[key] = (count[key] ?: 0) + 1
        }
        val bestK = HashMap<Int, Pair<Int, Int>>()      // golden id -> (kotlin id, count)
        val bestG = HashMap<Int, Pair<Int, Int>>()      // kotlin id -> (golden id, count)
        for ((pair, n) in count.entries.sortedWith(compareBy({ it.key.first }, { it.key.second }))) {
            if (n > (bestK[pair.first]?.second ?: 0)) bestK[pair.first] = pair.second to n
            if (n > (bestG[pair.second]?.second ?: 0)) bestG[pair.second] = pair.first to n
        }
        var agree = 0
        for (r in g.indices) {
            val outG = g[r] >= 0
            val outK = k[r] < ByteTrackLite.FRESH_ID_BASE
            val ok = when {
                outG != outK -> false
                !outG -> true
                else -> bestK[g[r]]?.first == k[r] && bestG[k[r]]?.first == g[r]
            }
            if (ok) agree++
        }
        return if (g.isEmpty()) 1.0 else agree.toDouble() / g.size
    }

    @Test
    fun idPartitionAgreesWithUltralyticsBytetrackOnAllSequences() {
        val params = golden.getJSONObject("params")
        assertEquals(0.25, params.getDouble("track_high_thresh"), 0.0)
        assertEquals(0.1, params.getDouble("track_low_thresh"), 0.0)
        assertEquals(0.25, params.getDouble("new_track_thresh"), 0.0)
        assertEquals(30, params.getInt("track_buffer"))
        assertEquals(0.8, params.getDouble("match_thresh"), 0.0)
        assertTrue(params.getBoolean("fuse_score"))
        val seqs = golden.getJSONArray("sequences")
        assertTrue("sequences ${seqs.length()}", seqs.length() > 0)
        for (si in 0 until seqs.length()) {
            val seq = seqs.getJSONObject(si)
            val classes = seq.getJSONArray("classes").let { a -> List(a.length()) { a.getString(it) } }
            val frames = seq.getJSONArray("frames")
            val tracker = ByteTrackLite()
            val want = ArrayList<Int>()
            val got = ArrayList<Int>()
            for (fi in 0 until frames.length()) {
                val f = frames.getJSONObject(fi)
                val dets = f.getJSONArray("dets")
                val ids = f.getJSONArray("ids")
                assertEquals("frame $fi", dets.length(), ids.length())
                val boxes = List(dets.length()) { i ->
                    val d = dets.getJSONArray(i)
                    val cls = d.getInt(5)
                    DetBox(d.getDouble(0).toFloat(), d.getDouble(1).toFloat(), d.getDouble(2).toFloat(), d.getDouble(3).toFloat(),
                        d.getDouble(4).toFloat(), cls, classes[cls])
                }
                val tracks = tracker.update(boxes)
                assertEquals("frame $fi", boxes.size, tracks.size)
                for (i in boxes.indices) {
                    assertEquals("frame $fi row $i raw box", boxes[i], tracks[i].box)
                    assertEquals(0, tracks[i].age)
                    assertFalse(tracks[i].predicted)
                    want += ids.getInt(i)
                    got += tracks[i].id
                }
            }
            val a = agreement(want, got)
            val flagMismatch = want.indices.count { (want[it] >= 0) != (got[it] < ByteTrackLite.FRESH_ID_BASE) }
            println("ByteTrackLite golden ${seq.getString("run")}: agreement ${"%.4f".format(a)} over ${want.size} rows ($flagMismatch output flag mismatches)")
            assertTrue("sequence ${seq.getString("run")}: agreement $a < 0.99", a >= 0.99)
        }
    }

    /** amendment 29 tracker=bt_k: the output box of every row BYTETracker outputs equals its Kalman box (golden "kbox") within 0.01 px. */
    @Test
    fun kalmanBoxesMatchUltralyticsOutputBoxes() {
        val seqs = golden.getJSONArray("sequences")
        for (si in 0 until seqs.length()) {
            val seq = seqs.getJSONObject(si)
            val classes = seq.getJSONArray("classes").let { a -> List(a.length()) { a.getString(it) } }
            val frames = seq.getJSONArray("frames")
            val tracker = ByteTrackLite(kalmanBox = true)
            var n = 0
            var maxErr = 0.0
            var rawRowsOk = 0
            for (fi in 0 until frames.length()) {
                val f = frames.getJSONObject(fi)
                val dets = f.getJSONArray("dets")
                val kbox = f.getJSONArray("kbox")
                val boxes = List(dets.length()) { i ->
                    val d = dets.getJSONArray(i)
                    val cls = d.getInt(5)
                    DetBox(d.getDouble(0).toFloat(), d.getDouble(1).toFloat(), d.getDouble(2).toFloat(), d.getDouble(3).toFloat(),
                        d.getDouble(4).toFloat(), cls, classes[cls])
                }
                val tracks = tracker.update(boxes)
                for (i in boxes.indices) {
                    if (kbox.isNull(i)) {
                        // not output by BYTETracker: fresh id, raw detector box
                        if (tracks[i].id >= ByteTrackLite.FRESH_ID_BASE && tracks[i].box == boxes[i]) rawRowsOk++
                        continue
                    }
                    val k = kbox.getJSONArray(i)
                    val b = tracks[i].box
                    val e = maxOf(kotlin.math.abs(b.x1 - k.getDouble(0)), kotlin.math.abs(b.y1 - k.getDouble(1)),
                        kotlin.math.abs(b.x2 - k.getDouble(2)), kotlin.math.abs(b.y2 - k.getDouble(3)))
                    maxErr = maxOf(maxErr, e)
                    n++
                }
            }
            println("ByteTrackLite bt_k ${seq.getString("run")}: $n Kalman boxes, max |err| ${"%.5f".format(maxErr)} px, raw rows ok $rawRowsOk")
            assertTrue("sequence ${seq.getString("run")}: Kalman box max error $maxErr px", maxErr <= 0.01)
            assertTrue(n > 0)
        }
    }

    private fun box(x: Float, score: Float = 0.9f, y: Float = 100f, w: Float = 60f, h: Float = 40f) = DetBox(x, y, x + w, y + h, score, 0, "car")

    @Test
    fun twoSeparatedBoxesKeepTheirIdsOver10Frames() {
        val tr = ByteTrackLite()
        for (f in 0 until 10) {
            val out = tr.update(listOf(box(100f + f), box(500f + f, y = 300f)))
            assertEquals(listOf(1, 2), out.map { it.id })
            assertEquals(listOf(f + 1, f + 1), out.map { it.hits })
        }
    }

    @Test
    fun lowScoreDetectionNeverCreatesATrack() {
        val tr = ByteTrackLite()
        val seen = HashSet<Int>()
        for (f in 0 until 6) {
            val t = tr.update(listOf(box(100f + f, score = 0.2f))).single()
            assertTrue("frame $f id ${t.id}", t.id >= ByteTrackLite.FRESH_ID_BASE)
            assertEquals(1, t.hits)
            assertTrue(seen.add(t.id))
        }
        // no track exists: the first high-score detection takes ByteTrack id 1 (a later frame: shown from its second frame on)
        assertTrue(tr.update(listOf(box(100f))).single().id >= ByteTrackLite.FRESH_ID_BASE)
        assertEquals(1, tr.update(listOf(box(100f))).single().id)
    }

    @Test
    fun trackMissingFor30FramesIsFoundAgainAndFor32FramesIsRemoved() {
        fun run(missing: Int): Int {
            val tr = ByteTrackLite()
            repeat(3) { assertEquals(1, tr.update(listOf(box(100f))).single().id) }
            repeat(missing) { assertTrue(tr.update(emptyList()).isEmpty()) }
            var id = -1
            repeat(2) { id = tr.update(listOf(box(100f))).single().id }     // a new track is output from its second frame on
            return id
        }
        assertEquals(1, run(30))                                           // frame_id - end_frame = 30 is not > track_buffer
        // BYTETracker drops a lost track from the pool one frame after it is marked removed (31 missing frames), so 32 are certain
        val after32 = run(32)
        assertNotEquals(1, after32)
        assertEquals(2, after32)
    }

    @Test
    fun clearRestartsTheIdCounter() {
        val tr = ByteTrackLite()
        assertEquals(listOf(1), tr.update(listOf(box(100f))).map { it.id })
        tr.clear()
        assertEquals(listOf(1), tr.update(listOf(box(300f))).map { it.id })
        assertEquals(1, tr.predict().size)
        tr.clear()
        assertTrue(tr.predict().isEmpty())
    }

    @Test
    fun predictExtrapolatesTheLastTracksForTwoCalls() {
        val tr = ByteTrackLite()
        tr.update(listOf(box(10f)))
        val id = tr.update(listOf(box(20f))).single().id          // +10 px / frame
        val p = tr.predict().single()
        assertEquals(id, p.id)
        assertTrue(p.predicted)
        assertEquals(30f, p.box.x1, 1e-4f)
        assertEquals(60f, p.box.w, 1e-4f)
        assertEquals(2, p.hits)
        assertEquals(1, tr.predict().size)
        assertTrue(tr.predict().isEmpty())
        val back = tr.update(listOf(box(32f))).single()
        assertEquals(id, back.id)
        assertFalse(back.predicted)
        assertEquals(0, back.age)
    }

    @Test
    fun assignmentIsTheMinimumTotalCostWithTheCutoff() {
        // greedy on the smallest cost would pair (0,0)+(1,1) = 1.0; the optimum is (0,1)+(1,0) = 0.35
        val a = ByteTrackLite.linearAssignment(arrayOf(floatArrayOf(0.1f, 0.2f), floatArrayOf(0.15f, 0.9f)), 0.8)
        assertEquals(listOf(listOf(0, 1), listOf(1, 0)), a.matches.map { it.toList() })
        assertTrue(a.unmatchedA.isEmpty() && a.unmatchedB.isEmpty())
        // costs above the threshold are never matched, rectangular input
        val b = ByteTrackLite.linearAssignment(arrayOf(floatArrayOf(0.9f, 0.3f, 1.0f), floatArrayOf(0.95f, 0.85f, 0.7f)), 0.8)
        assertEquals(listOf(listOf(0, 1), listOf(1, 2)), b.matches.map { it.toList() })
        assertTrue(b.unmatchedA.isEmpty())
        assertEquals(listOf(0), b.unmatchedB)
        val c = ByteTrackLite.linearAssignment(arrayOf(floatArrayOf(0.9f, 1.0f)), 0.8)
        assertTrue(c.matches.isEmpty())
        assertEquals(listOf(0), c.unmatchedA)
        assertEquals(listOf(0, 1), c.unmatchedB)
        val e = ByteTrackLite.linearAssignment(emptyArray<FloatArray>(), 0.8)
        assertTrue(e.matches.isEmpty() && e.unmatchedA.isEmpty() && e.unmatchedB.isEmpty())
    }

    @Test
    fun simpleTrackerIsAnObjectTrackerAndStaysTheDefault() {
        val tr: ObjectTracker = SimpleTracker()
        val id = tr.update(listOf(box(10f))).single().id
        assertEquals(id, tr.update(listOf(box(12f))).single().id)
        tr.clear()
        assertTrue(tr.predict().isEmpty())
    }

    @Test
    fun fpsConfigParsesTheTrackerExtra() {
        assertEquals("simple", FpsConfig().tracker)
        assertEquals("simple", FpsConfig.fromExtras(emptyMap()).tracker)
        assertEquals("simple", FpsConfig.fromExtras(mapOf("tracker" to " ")).tracker)
        assertEquals("simple", AppDefaults.interactiveFps().tracker)
        assertEquals("bt", FpsConfig.fromExtras(mapOf("tracker" to "bt")).tracker)
        assertEquals("simple", FpsConfig.fromExtras(mapOf("tracker" to "simple")).tracker)
        assertEquals("bt", FpsConfig.fromExtras(mapOf("tracker" to "bt")).toJson().getString("tracker"))
        assertEquals("simple", FpsConfig().toJson().getString("tracker"))
        assertTrue("tracker" in FpsConfig.KEYS)
        try {
            FpsConfig.fromExtras(mapOf("tracker" to "x"))
            fail("expected IllegalArgumentException")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("tracker"))
        }
    }
}
