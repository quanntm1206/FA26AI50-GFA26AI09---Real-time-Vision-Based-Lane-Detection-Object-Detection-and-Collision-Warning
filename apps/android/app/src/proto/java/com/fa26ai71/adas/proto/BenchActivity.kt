package com.fa26ai71.adas.proto

import android.app.Activity
import android.graphics.Color
import android.os.Bundle
import android.os.PowerManager
import android.util.Log
import android.view.Gravity
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.TextView
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Headless on-device bench entry: `adb shell am start -n <pkg>/…BenchActivity --es set <name>`.
 *
 * Optional extras: `conf`, `resize`, `ufld_decode`, `dump_logits`, `precision`, `lane_precision`, `det_model`, `det_backend`, `lane_model`.
 */
class BenchActivity : Activity() {
    private val tag = "AdasBench"
    private val executor = Executors.newSingleThreadExecutor()
    private val finished = AtomicBoolean(false)
    private lateinit var statusView: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        statusView = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 18f
            setPadding(48, 48, 48, 48)
            gravity = Gravity.CENTER
            text = "Bench starting…"
        }
        setContentView(
            FrameLayout(this).apply {
                setBackgroundColor(Color.BLACK)
                addView(
                    statusView,
                    FrameLayout.LayoutParams(
                        FrameLayout.LayoutParams.MATCH_PARENT,
                        FrameLayout.LayoutParams.MATCH_PARENT,
                    ),
                )
            },
        )

        // amendment 58 level 3: model-metadata latency bench (OpModelBench); the set-based path below is unchanged
        val opVariant = intent?.getStringExtra("op_variant")?.trim().orEmpty()
        if (opVariant.isNotEmpty()) {
            val opFile = intent?.getStringExtra("op_file")?.trim().orEmpty()
            val opTag = intent?.getStringExtra("op_tag")?.trim().orEmpty().ifEmpty { opVariant }
            val placement = intent?.getStringExtra("op_placement") == "1"
            val durationS = OpBenchPlan.parseDurationS(intent?.getStringExtra("op_duration_s"))
            statusView.text = "OpBench $opVariant\nloading."
            executor.execute {
                try {
                    OpModelBench(this) { s -> runOnUiThread { statusView.text = "OpBench $opTag\n$s" } }
                        .run(opVariant, opFile, opTag, placement, durationS)
                    runOnUiThread { statusView.text = "DONE $opTag" }
                } catch (t: Throwable) {
                    Log.e(tag, "op bench failed: ${t.message}", t)
                    runOnUiThread { statusView.text = "ERROR: ${t.message}" }
                } finally {
                    finishSoon()
                }
            }
            return
        }

        val setName = intent?.getStringExtra("set")?.trim().orEmpty()
        if (setName.isEmpty()) {
            statusView.text = "ERROR: missing --es set <name>"
            Log.e(tag, "missing set extra")
            finishSoon()
            return
        }

        val extras = try {
            BenchExtras.parse(
                confRaw = intent?.getStringExtra("conf") ?: intent?.extras?.get("conf")?.toString(),
                resizeRaw = intent?.getStringExtra("resize"),
                ufldDecodeRaw = intent?.getStringExtra("ufld_decode"),
                dumpLogitsRaw = intent?.getStringExtra("dump_logits")
                    ?: intent?.extras?.get("dump_logits")?.toString(),
                precisionRaw = intent?.getStringExtra("precision")?.trim()?.ifEmpty { null },
                lanePrecisionRaw = intent?.getStringExtra("lane_precision")?.trim()?.ifEmpty { null },
                detModelRaw = intent?.getStringExtra("det_model"),
                detBackendRaw = intent?.getStringExtra("det_backend"),
                laneModelRaw = intent?.getStringExtra("lane_model"),
                detVariantRaw = intent?.getStringExtra("det_variant"),
                gpuOptsRaw = intent?.getStringExtra("gpu_opts"),
                laneThreadsRaw = intent?.getStringExtra("lane_threads"),
            )
        } catch (t: Throwable) {
            statusView.text = "ERROR: ${t.message}"
            Log.e(tag, "bad extras", t)
            finishSoon()
            return
        }

        statusView.text = "Bench set=$setName\nloading…"
        executor.execute {
            try {
                BenchRunner(this, extras) { index, total, module, thermal ->
                    runOnUiThread {
                        statusView.text =
                            "Bench $index/$total\nmodule=$module\nthermal=${thermalName(thermal)}"
                    }
                }.run(setName)
                runOnUiThread {
                    statusView.text = "DONE set=$setName"
                }
            } catch (t: Throwable) {
                Log.e(tag, "bench failed: ${t.message}", t)
                runOnUiThread {
                    statusView.text = "ERROR: ${t.message}"
                }
            } finally {
                finishSoon()
            }
        }
    }

    private fun finishSoon() {
        if (!finished.compareAndSet(false, true)) return
        statusView.postDelayed({
            try {
                finish()
            } catch (_: Throwable) {
            }
        }, 800L)
    }

    private fun thermalName(status: Int): String = when (status) {
        PowerManager.THERMAL_STATUS_NONE -> "NONE"
        PowerManager.THERMAL_STATUS_LIGHT -> "LIGHT"
        PowerManager.THERMAL_STATUS_MODERATE -> "MODERATE"
        PowerManager.THERMAL_STATUS_SEVERE -> "SEVERE"
        PowerManager.THERMAL_STATUS_CRITICAL -> "CRITICAL"
        else -> "HOT$status"
    }

    override fun onDestroy() {
        executor.shutdownNow()
        super.onDestroy()
    }
}
