package vn.fa26.adaspipe

import android.graphics.Bitmap
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.net.Socket
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger

/**
 * M2: the phone is the camera. Frames decoded on the phone are JPEG-encoded and sent to the PC over TCP
 * (`adb reverse tcp:PORT tcp:PORT`, phone connects to 127.0.0.1:PORT). Wire format per frame:
 *   int32 header_len | header JSON {frame, video_ms, speed_mps, t_send_ns, decode_ms, jpeg_ms} | int32 jpeg_len | jpeg
 * The PC answers each processed frame with one line of JSON {frame, pc_ms}; the phone logs the round trip
 * (send -> answer, phone clock only, so no clock sync is needed). Like a live camera, a frame due while the PC is
 * still busy with the previous one is dropped (counted), unless `queue` is set.
 */
class Streamer(port: Int, private val quality: Int, private val queue: Boolean) {
    private val sock = Socket("127.0.0.1", port).apply { tcpNoDelay = true }
    private val out = DataOutputStream(sock.getOutputStream().buffered(1 shl 20))
    private val inp = DataInputStream(sock.getInputStream())
    private val sentAt = ConcurrentHashMap<Int, Long>()
    private val inFlight = AtomicInteger(0)
    val acks = java.util.Collections.synchronizedList(ArrayList<JSONObject>())
    var dropped = 0
        private set
    private val reader = Thread {
        try {
            val br = inp.bufferedReader()
            while (true) {
                val line = br.readLine() ?: break
                val j = JSONObject(line)
                val t0 = sentAt.remove(j.getInt("frame")) ?: continue
                j.put("rtt_ms", (System.nanoTime() - t0) / 1e6)
                acks.add(j); inFlight.decrementAndGet()
            }
        } catch (_: Exception) {}
    }.apply { isDaemon = true; start() }

    /** Returns false if the frame was dropped because the PC was busy. */
    fun send(frame: Int, videoMs: Long, speed: Double?, bmp: Bitmap, decodeMs: Double): Boolean {
        if (!queue && inFlight.get() > 0) { dropped++; return false }
        val t0 = System.nanoTime()
        val bos = ByteArrayOutputStream(200_000)
        bmp.compress(Bitmap.CompressFormat.JPEG, quality, bos)
        val jpeg = bos.toByteArray()
        val tJ = (System.nanoTime() - t0) / 1e6
        val hdr = JSONObject().put("frame", frame).put("video_ms", videoMs).put("speed_mps", speed ?: JSONObject.NULL)
            .put("decode_ms", decodeMs).put("jpeg_ms", tJ).put("jpeg_bytes", jpeg.size)
        val t1 = System.nanoTime()
        hdr.put("t_send_ns", t1)
        val hb = hdr.toString().toByteArray()
        sentAt[frame] = t1; inFlight.incrementAndGet()
        out.writeInt(hb.size); out.write(hb); out.writeInt(jpeg.size); out.write(jpeg); out.flush()
        return true
    }

    fun waitIdle(timeoutMs: Long) {
        val end = System.currentTimeMillis() + timeoutMs
        while (inFlight.get() > 0 && System.currentTimeMillis() < end) Thread.sleep(5)
    }

    fun close() {
        try { out.writeInt(0); out.flush() } catch (_: Exception) {}
        sock.close()
    }
}
