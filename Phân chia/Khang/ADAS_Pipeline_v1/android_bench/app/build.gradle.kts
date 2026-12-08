plugins { id("com.android.application") }

android {
    namespace = "vn.fa26.ortbench"
    compileSdk = 35
    defaultConfig {
        applicationId = "vn.fa26.ortbench"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
        ndk { abiFilters += "arm64-v8a" }   // Galaxy A73 (Snapdragon 778G)
    }
    buildTypes { getByName("release") { isMinifyEnabled = false; signingConfig = signingConfigs.getByName("debug") } }
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
}

dependencies {
    // same ONNX Runtime version as the team's LaneTeach app (apps/android/app/build.gradle.kts)
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
}
