package com.fa26ai71.adas.proto

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Test
import java.nio.charset.StandardCharsets
import kotlin.math.abs

class SpeedKalmanTest {
    @Test
    fun goldenSteps() {
        val golden = load("proto/speed_kalman_golden.json")
        val params = golden.getJSONObject("params")
        val p0 = params.getJSONArray("p0")
        val kf = SpeedKalman(
            qAcc = params.getDouble("q_acc"),
            qBias = params.getDouble("q_bias"),
            rGps = params.getDouble("r_gps"),
            p0 = p0.getDouble(0) to p0.getDouble(1),
        )
        val steps = golden.getJSONArray("steps")
        var lastT: Double? = null
        for (i in 0 until steps.length()) {
            val s = steps.getJSONObject(i)
            val t = s.getDouble("t")
            val a = s.getDouble("a_meas")
            if (lastT != null) {
                kf.predict(a, t - lastT!!)
            }
            if (s.has("gps")) {
                kf.update(s.getDouble("gps"))
            }
            lastT = t
            assertRel(s.getDouble("v"), kf.speed()!!, 1e-9)
            assertRel(s.getDouble("b"), kf.bias()!!, 1e-9)
            assertRel(s.getDouble("P00"), kf.p00()!!, 1e-9)
        }
    }

    private fun assertRel(expected: Double, actual: Double, tol: Double) {
        val denom = maxOf(1.0, abs(expected))
        assertEquals(expected, actual, tol * denom)
    }

    private fun load(path: String): JSONObject {
        val stream = javaClass.classLoader!!.getResourceAsStream(path)
            ?: error("missing resource")
        return JSONObject(stream.bufferedReader(StandardCharsets.UTF_8).readText())
    }
}
