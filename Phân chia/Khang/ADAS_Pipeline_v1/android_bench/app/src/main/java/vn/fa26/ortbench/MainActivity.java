package vn.fa26.ortbench;

import android.app.Activity;
import android.os.Bundle;
import android.os.PowerManager;
import android.os.SystemClock;
import android.util.Log;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileWriter;
import java.nio.FloatBuffer;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;

/**
 * ONNX Runtime latency benchmark for one model (CPU EP, batch 1, random input).
 * Launch: am start -n vn.fa26.ortbench/.MainActivity --es model X.onnx --es tag T --ei warmup 20 --ei iters 100
 *         [--ei threads 0] [--ei dyn 2]
 * Model is read from the app's external files dir; result JSON is written next to it as bench_<tag>.json.
 * Only session.run() is timed (no pre/post-processing, no NMS).
 */
public class MainActivity extends Activity {
    private static final String TAG = "OrtBench";

    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);
        final String model = getIntent().getStringExtra("model");
        final String tag = getIntent().getStringExtra("tag");
        final int warmup = getIntent().getIntExtra("warmup", 20);
        final int iters = getIntent().getIntExtra("iters", 100);
        final int threads = getIntent().getIntExtra("threads", 0);
        final int dyn = getIntent().getIntExtra("dyn", 2);
        new Thread(() -> {
            File dir = getExternalFilesDir(null);
            File out = new File(dir, "bench_" + tag + ".json");
            try {
                out.delete();
                File mf = new File(dir, model);
                String json = run(mf, tag, warmup, iters, threads, dyn);
                try (FileWriter w = new FileWriter(out)) { w.write(json); }
                Log.i(TAG, "DONE " + tag + " " + json);
            } catch (Throwable t) {
                Log.e(TAG, "FAIL " + tag, t);
                try (FileWriter w = new FileWriter(out)) { w.write("{\"tag\":\"" + tag + "\",\"error\":\"" + t + "\"}"); }
                catch (Exception ignored) { }
            }
            runOnUiThread(this::finish);
        }).start();
    }

    private int thermal() {
        PowerManager pm = (PowerManager) getSystemService(POWER_SERVICE);
        return pm.getCurrentThermalStatus();
    }

    private static String sha256(File f) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        try (FileInputStream in = new FileInputStream(f)) {
            byte[] buf = new byte[1 << 20];
            int n;
            while ((n = in.read(buf)) > 0) md.update(buf, 0, n);
        }
        StringBuilder sb = new StringBuilder();
        for (byte x : md.digest()) sb.append(String.format("%02x", x));
        return sb.toString();
    }

    private String run(File mf, String tag, int warmup, int iters, int threads, int dyn) throws Exception {
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions so = new OrtSession.SessionOptions();
        so.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        if (threads > 0) so.setIntraOpNumThreads(threads);
        long t0 = SystemClock.elapsedRealtimeNanos();
        OrtSession s = env.createSession(mf.getAbsolutePath(), so);
        double loadMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6;

        Map<String, OnnxTensor> inputs = new HashMap<>();
        StringBuilder shapes = new StringBuilder();
        Random rnd = new Random(17);
        for (Map.Entry<String, NodeInfo> e : s.getInputInfo().entrySet()) {
            long[] shape = ((TensorInfo) e.getValue().getInfo()).getShape().clone();
            long n = 1;
            for (int i = 0; i < shape.length; i++) { if (shape[i] < 0) shape[i] = dyn; n *= shape[i]; }
            float[] data = new float[(int) n];
            for (int i = 0; i < data.length; i++) data[i] = rnd.nextFloat();
            inputs.put(e.getKey(), OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape));
            shapes.append(e.getKey()).append(Arrays.toString(shape)).append(' ');
        }
        int thermalStart = thermal();
        for (int i = 0; i < warmup; i++) s.run(inputs).close();
        double[] ms = new double[iters];
        for (int i = 0; i < iters; i++) {
            long a = SystemClock.elapsedRealtimeNanos();
            s.run(inputs).close();
            ms[i] = (SystemClock.elapsedRealtimeNanos() - a) / 1e6;
        }
        int thermalEnd = thermal();
        double[] sorted = ms.clone();
        Arrays.sort(sorted);
        double mean = 0;
        for (double v : ms) mean += v;
        mean /= ms.length;
        StringBuilder all = new StringBuilder();
        for (int i = 0; i < ms.length; i++) all.append(i == 0 ? "" : ",").append(String.format("%.3f", ms[i]));
        return String.format(
            "{\"tag\":\"%s\",\"model\":\"%s\",\"model_sha256\":\"%s\",\"inputs\":\"%s\",\"ep\":\"CPU\",\"intra_threads\":%d,"
                + "\"warmup\":%d,\"n\":%d,\"load_ms\":%.1f,\"p50_ms\":%.3f,\"p95_ms\":%.3f,\"mean_ms\":%.3f,\"min_ms\":%.3f,"
                + "\"thermal_status_start\":%d,\"thermal_status_end\":%d,\"ort\":\"1.20.0\",\"device\":\"%s\",\"ms\":[%s]}",
            tag, mf.getName(), sha256(mf), shapes.toString().trim(), threads, warmup, iters, loadMs,
            sorted[(int) Math.round(0.50 * (iters - 1))], sorted[(int) Math.round(0.95 * (iters - 1))], mean, sorted[0],
            thermalStart, thermalEnd, android.os.Build.MODEL, all);
    }
}
