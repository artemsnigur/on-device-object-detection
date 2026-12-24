package com.louistrls.yolomini

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.Log
import org.vosk.Model
import org.vosk.Recognizer
import org.vosk.android.RecognitionListener
import org.vosk.android.SpeechService
import java.io.File
import java.util.concurrent.Executors

/**
 * Offline, continuous voice-command recognition with Vosk.
 *
 * The recognizer is limited to [VoiceCommand] phrases, which keeps it accurate in noise and
 * cheap on CPU. The model is copied from assets to internal storage once, then loaded on a
 * private worker thread. Call [start], [stop], [setPaused] and [close] from the main thread;
 * [onCommand] and [onState] are delivered on the main thread.
 */
class VoiceCommandListener(
    context: Context,
    private val onCommand: (VoiceCommand) -> Unit,
    private val onState: (State) -> Unit,
) : AutoCloseable {
    enum class State { LOADING, LISTENING, ERROR }

    companion object {
        private const val TAG = "YoloMiniVoice"
        private const val SAMPLE_RATE = 16000f
        private const val MODEL_ASSET = "vosk-model-en-us"
        // Change this when the model in assets changes, so the installed copy is refreshed.
        private const val MODEL_VERSION = "vosk-model-small-en-us-0.15"
        private const val MARKER = ".version"
    }

    private val appContext = context.applicationContext
    private val mainHandler = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor()

    // Only the worker thread touches these.
    private var model: Model? = null
    private var recognizer: Recognizer? = null
    private var service: SpeechService? = null

    // Every start/stop/close invalidates callbacks from the previous session.
    @Volatile private var generation = 0

    fun start() {
        if (worker.isShutdown) return
        val session = ++generation
        onState(State.LOADING)
        worker.execute {
            if (session != generation) return@execute
            try {
                releaseService()
                val loaded = model ?: Model(installModel().absolutePath).also { model = it }
                val newRecognizer = Recognizer(loaded, SAMPLE_RATE, VoiceCommand.grammarJson())
                recognizer = newRecognizer
                val newService = SpeechService(newRecognizer, SAMPLE_RATE)
                service = newService
                if (session != generation) {
                    releaseService()
                    return@execute
                }
                check(newService.startListening(listener(session))) { "Microphone is already in use" }
                post(session) { onState(State.LISTENING) }
            } catch (error: Exception) {
                fail(session, error)
            } catch (error: LinkageError) {
                fail(session, error)
            }
        }
    }

    fun stop() {
        generation++
        if (!worker.isShutdown) worker.execute { releaseService() }
    }

    /** Pauses recognition, e.g. while the app itself speaks, without releasing the microphone. */
    fun setPaused(paused: Boolean) {
        if (!worker.isShutdown) worker.execute { service?.setPause(paused) }
    }

    override fun close() {
        if (worker.isShutdown) return
        generation++
        worker.execute {
            releaseService()
            model?.close()
            model = null
        }
        worker.shutdown()
    }

    private fun listener(session: Int) = object : RecognitionListener {
        // Vosk delivers these on the main thread.
        override fun onResult(hypothesis: String) {
            if (session != generation) return
            VoiceCommand.fromVoskResult(hypothesis)?.let(onCommand)
        }

        override fun onFinalResult(hypothesis: String) = onResult(hypothesis)
        override fun onPartialResult(hypothesis: String) = Unit
        override fun onTimeout() = Unit

        override fun onError(error: Exception) {
            Log.e(TAG, "Recognition failed", error)
            if (session == generation) onState(State.ERROR)
        }
    }

    private fun fail(session: Int, error: Throwable) {
        Log.e(TAG, "Could not start voice commands", error)
        releaseService()
        post(session) { onState(State.ERROR) }
    }

    private fun post(session: Int, action: () -> Unit) {
        mainHandler.post { if (session == generation) action() }
    }

    private fun releaseService() {
        service?.let {
            it.stop()
            it.shutdown()
        }
        service = null
        recognizer?.close()
        recognizer = null
    }

    /** Copies the model out of the APK once; Vosk needs real files on disk. */
    internal fun installModel(): File {
        val target = File(appContext.filesDir, MODEL_ASSET)
        val marker = File(target, MARKER)
        if (marker.isFile && marker.readText() == MODEL_VERSION) return target
        val temp = File(appContext.filesDir, "$MODEL_ASSET.tmp")
        temp.deleteRecursively()
        target.deleteRecursively()
        copyAsset(MODEL_ASSET, temp)
        File(temp, MARKER).writeText(MODEL_VERSION)
        check(temp.renameTo(target)) { "Could not install the voice model" }
        return target
    }

    private fun copyAsset(path: String, destination: File) {
        val children = appContext.assets.list(path).orEmpty()
        if (children.isEmpty()) {
            appContext.assets.open(path).use { input -> destination.outputStream().use(input::copyTo) }
        } else {
            destination.mkdirs()
            children.forEach { copyAsset("$path/$it", File(destination, it)) }
        }
    }
}
