plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// app_fps_protocol_v1 addendum 75c: the Lyne-ADAS L1 pipeline (MIT, commit 09da6dc) fed from A73 video clips on the phone.
// Lyne's sources + models are copied by scripts/ext75/lynebench_sync.py (not committed); only the harness in com.fa26ai71.lynebench is ours.
android {
    namespace = "com.lyne.adas.l1"          // Lyne's sources reference com.lyne.adas.l1.BuildConfig
    compileSdk = 35
    defaultConfig {
        applicationId = "com.fa26ai71.lynebench"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "0.1-lyne-09da6dc"
    }
    buildTypes {
        release {
            isMinifyEnabled = false
            // debuggable for run-as (clips copied into files/ like the 74 runner); Lyne has no debug-only work besides 2 Log.v/d calls
            isDebuggable = true
            signingConfig = signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures { buildConfig = true }
    androidResources { noCompress += "tflite" }
    packaging { jniLibs { useLegacyPackaging = true } }
    lint { checkReleaseBuilds = false }          // lint jars are not cached (offline build); bench module only
}

dependencies {
    // Lyne pins LiteRT 1.0.1; 1.4.2 is the cached version of the main app (same org.tensorflow.lite API), disclosed in addendum 75c
    implementation("com.google.ai.edge.litert:litert:1.4.2")
    implementation("com.google.ai.edge.litert:litert-gpu:1.4.2")
    implementation("com.google.ai.edge.litert:litert-gpu-api:1.4.2")
}
