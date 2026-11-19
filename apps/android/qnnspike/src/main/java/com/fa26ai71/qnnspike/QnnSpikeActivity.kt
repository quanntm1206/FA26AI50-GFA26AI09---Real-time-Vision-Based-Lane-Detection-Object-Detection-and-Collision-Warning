package com.fa26ai71.qnnspike

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.Activity
import android.app.Application
import android.os.Bundle
import android.os.SystemClock
import android.system.Os
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.concurrent.thread

/** FastRPC finds the HTP skel libraries through ADSP_LIBRARY_PATH; set it to the app's extracted native lib dir before any QNN call. */
class QnnSpikeApp : Application() {
    override fun onCreate() {
        super.onCreate()
        val libs = applicationInfo.nativeLibraryDir
        Os.setenv("ADSP_LIBRARY_PATH", "$libs;/vendor/lib64/rfs/dsp/snap;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp", true)
        Os.setenv("LD_LIBRARY_PATH", libs, true)
    }
}

/**
 * app_fps_protocol_v1 amendment 1, spike 7: an ONNX model (QDQ) through onnxruntime's QNN EP on the Hexagon HTP of the A73.
 * Extras: model (file under files/), backend htp | gpu | cpu (QNN backend), fallback on | off (off = session.disable_cpu_ep_fallback,
 * so a graph the HTP cannot take fails instead of running on the CPU), warmup, iters, tag. Writes files/spike/<tag>.json + DONE_<tag>.
 */
class QnnSpikeActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val model = intent.getStringExtra("model") ?: "model.onnx"
        val backend = intent.getStringExtra("backend") ?: "htp"
        val fallback = intent.getStringExtra("fallback") ?: "off"
        val warmup = intent.getIntExtra("warmup", 20)
        val iters = intent.getIntExtra("iters", 200)
        val mode = intent.getStringExtra("mode") ?: "latency"      // latency | dump
        val inputs = intent.getStringExtra("inputs") ?: "inputs"   // dump: folder under files/ with <name>.bin inputs
        val tag = intent.getStringExtra("tag") ?: "${model.substringBefore('.')}_$backend"
        val outDir = File(filesDir, "spike").apply { mkdirs() }
        thread(name = "qnnspike") {
            val res = JSONObject().put("tag", tag).put("model", model).put("backend", backend).put("cpu_fallback", fallback)
                .put("adsp_library_path", Os.getenv("ADSP_LIBRARY_PATH"))
            try {
                val env = OrtEnvironment.getEnvironment()
                val so = OrtSession.SessionOptions()
                so.addConfigEntry("session.disable_cpu_ep_fallback", if (fallback == "off") "1" else "0")
                val qnn = HashMap<String, String>()
                qnn["backend_type"] = backend
                if (backend == "htp") {
                    qnn["htp_performance_mode"] = "burst"
                    qnn["htp_graph_finalization_optimization_mode"] = "3"
                }
                so.addQnn(qnn)
                val t0 = SystemClock.elapsedRealtimeNanos()
                val sess = env.createSession(File(filesDir, model).absolutePath, so)
                res.put("create_ms", (SystemClock.elapsedRealtimeNanos() - t0) / 1e6)
                val inName = sess.inputNames.first()
                val shape = (sess.inputInfo[inName]!!.info as ai.onnxruntime.TensorInfo).shape
                val n = shape.fold(1L) { a, b -> a * b }.toInt()
                if (mode == "dump") {
                    // every <name>.bin (float32 little-endian, the model input shape) in files/<inputs> -> files/spike/<tag>/<name>.bin (output 0)
                    val dst = File(outDir, tag).apply { mkdirs() }
                    val bins = File(filesDir, inputs).listFiles { f -> f.name.endsWith(".bin") }!!.sortedBy { it.name }
                    for (f in bins) {
                        val bb = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                        require(bb.remaining() == n) { "${f.name}: ${bb.remaining()} floats, model wants $n" }
                        OnnxTensor.createTensor(env, bb, shape).use { x ->
                            sess.run(mapOf(inName to x)).use { r ->
                                val out = (r[0] as OnnxTensor).floatBuffer
                                val ob = ByteBuffer.allocate(out.remaining() * 4).order(ByteOrder.LITTLE_ENDIAN)
                                ob.asFloatBuffer().put(out)
                                File(dst, f.name).writeBytes(ob.array())
                            }
                        }
                    }
                    res.put("ok", true).put("mode", "dump").put("dumped", bins.size).put("input_shape", shape.joinToString("x"))
                    sess.close()
                    File(outDir, "$tag.json").writeText(res.toString(2))
                    File(outDir, "DONE_$tag").writeText("ok")
                    runOnUiThread { finish() }
                    return@thread
                }
                val data = FloatArray(n) { (it % 255) / 255f }
                val ms = ArrayList<Double>()
                OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape).use { x ->
                    repeat(warmup) { sess.run(mapOf(inName to x)).close() }
                    repeat(iters) {
                        val s = SystemClock.elapsedRealtimeNanos()
                        sess.run(mapOf(inName to x)).close()
                        ms += (SystemClock.elapsedRealtimeNanos() - s) / 1e6
                    }
                }
                val sorted = ms.sorted()
                res.put("ok", true).put("input_shape", shape.joinToString("x"))
                    .put("run_ms", JSONObject().put("n", sorted.size).put("p50", sorted[sorted.size / 2])
                        .put("p95", sorted[(sorted.size * 95) / 100]).put("mean", sorted.average()))
                sess.close()
            } catch (t: Throwable) {
                Log.e("QnnSpike", "spike failed", t)
                res.put("ok", false).put("error", "${t.javaClass.name}: ${t.message}")
            }
            File(outDir, "$tag.json").writeText(res.toString(2))
            File(outDir, "DONE_$tag").writeText("ok")
            runOnUiThread { finish() }
        }
    }
}
