package com.fa26ai71.adas.proto

import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.InputStream

/**
 * Continuously reads ADAS framed messages from [input] without waiting on consumers.
 * Used by [PcStreamReceiver] and JVM tests.
 */
object PcStreamDrain {
    fun run(
        input: InputStream,
        running: () -> Boolean,
        onFrame: (JSONObject, ByteArray) -> Unit,
        onSensor: (JSONObject) -> Unit,
        onOther: (JSONObject, ByteArray) -> Unit = { _, _ -> },
        onProtocolError: (ProtocolError) -> Unit = {},
    ) {
        val buffered = if (input is BufferedInputStream) input else BufferedInputStream(input, 1 shl 16)
        val decoder = ProtocolDecoder()
        val chunk = ByteArray(65536)
        while (running()) {
            val n = try {
                buffered.read(chunk)
            } catch (_: Exception) {
                break
            }
            if (n < 0) break
            if (n == 0) continue
            decoder.feed(chunk, 0, n)
            while (running()) {
                val msg = try {
                    decoder.tryRead()
                } catch (e: ProtocolError) {
                    onProtocolError(e)
                    return
                } ?: break
                when (msg.first.optString("type")) {
                    "frame" -> onFrame(msg.first, msg.second)
                    "sensor" -> onSensor(msg.first)
                    else -> onOther(msg.first, msg.second)
                }
            }
        }
    }

    /** Apply GPS + IMU samples from a `sensor` header (phone_sim / protocol.py keys). */
    fun applySensor(
        header: JSONObject,
        onGps: (speedMps: Double, speedAccMps: Double?, tNs: Long) -> Unit,
        onImu: (sensor: String, x: Float, y: Float, z: Float, tNs: Long) -> Unit,
    ) {
        if (header.optString("type") != "sensor") return
        val defaultT = header.optLong("t_ns", 0L)
        val gps = header.optJSONArray("gps")
        if (gps != null) {
            for (i in 0 until gps.length()) {
                val g = gps.optJSONObject(i) ?: continue
                if (!g.has("speed_mps")) continue
                val speed = g.getDouble("speed_mps")
                val acc = when {
                    !g.has("speed_acc_mps") || g.isNull("speed_acc_mps") -> null
                    else -> g.optDouble("speed_acc_mps").takeIf { !it.isNaN() }
                }
                val tNs = when {
                    g.has("t_ns") -> g.optLong("t_ns")
                    g.has("elapsed_ns") -> g.optLong("elapsed_ns")
                    else -> defaultT
                }
                onGps(speed, acc, tNs)
            }
        }
        val imu = header.optJSONArray("imu")
        if (imu != null) {
            for (i in 0 until imu.length()) {
                val s = imu.optJSONObject(i) ?: continue
                val name = s.optString("sensor", "")
                if (name.isEmpty()) continue
                val tNs = when {
                    s.has("t_ns") -> s.optLong("t_ns")
                    s.has("elapsed_ns") -> s.optLong("elapsed_ns")
                    else -> defaultT
                }
                onImu(
                    name,
                    s.optDouble("x").toFloat(),
                    s.optDouble("y").toFloat(),
                    s.optDouble("z").toFloat(),
                    tNs,
                )
            }
        }
    }
}
