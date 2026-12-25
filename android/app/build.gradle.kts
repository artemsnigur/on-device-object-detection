plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "com.louistrls.yolomini"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.louistrls.yolomini.research"
        minSdk = 24
        targetSdk = 36
        versionCode = 2
        versionName = "1.1-research"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        // The participant phones (Galaxy S22, POCO F6 Pro) are 64-bit ARM; this keeps the APK small enough to send.
        ndk { abiFilters += "arm64-v8a" }
    }

    buildTypes {
        create("comparison") {
            initWith(getByName("debug"))
            applicationIdSuffix = ".comparison"
            versionNameSuffix = "-comparison"
            matchingFallbacks += listOf("debug")
        }
        release {
            isDebuggable = false
            isJniDebuggable = false
            signingConfig = signingConfigs.getByName("debug")
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
        create("benchmark") {
            initWith(getByName("release"))
            applicationIdSuffix = ".benchmark"
            versionNameSuffix = "-benchmark"
            isDebuggable = false
            isJniDebuggable = false
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
            matchingFallbacks += listOf("release")
        }
    }
    // Keep normal debug instrumentation unchanged unless an isolated comparison is requested.
    testBuildType = providers.gradleProperty("instrumentationBuildType").orElse("debug").get()
    sourceSets.getByName("benchmark").assets.srcDir(layout.buildDirectory.dir("generated/phoneBenchmarkAssets").get().asFile)
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }

    androidResources {
        noCompress.add("tflite")
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation(libs.androidx.appcompat)
    implementation(libs.material)
    implementation(libs.androidx.activity)
    implementation(libs.androidx.constraintlayout)
    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.junit)
    androidTestImplementation(libs.androidx.espresso.core)

    // Dependencies added to support camera handling and TensorFlow Lite

    // CameraX
    val camerax_version = "1.4.2" // was 1.3.0; 1.4 ships 16 KB page-aligned native libraries
    implementation("androidx.camera:camera-core:${camerax_version}")
    implementation("androidx.camera:camera-camera2:${camerax_version}")
    implementation("androidx.camera:camera-lifecycle:${camerax_version}")
    implementation("androidx.camera:camera-view:${camerax_version}")

    // LiteRT = the new name of TensorFlow Lite (engine + GPU acceleration).
    // Same org.tensorflow.lite code API, but 16 KB page-aligned native libraries (required by Google Play).
    implementation("com.google.ai.edge.litert:litert:1.4.2")
    implementation("com.google.ai.edge.litert:litert-gpu:1.4.2")
    implementation("com.google.ai.edge.litert:litert-gpu-api:1.4.2")

    // MobileNet uses its embedded metadata and MediaPipe's SSD postprocessing.
    implementation("com.google.mediapipe:tasks-vision:1.1.1")

    // Offline voice commands. The English model lives in assets/vosk-model-en-us.
    implementation("com.alphacephei:vosk-android:0.3.75")
    implementation("net.java.dev.jna:jna:5.18.1@aar")
}
