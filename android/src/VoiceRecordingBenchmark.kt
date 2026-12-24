package com.louistrls.yolomini

import android.content.Context
import android.os.SystemClock
import org.json.JSONArray
import org.json.JSONObject
import org.vosk.Model
import org.vosk.Recognizer
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Random
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Feeds the bundled speech clips, clean or mixed with seeded noise, through the app's Vosk model and
 * command grammar in the 0.2 s chunks that SpeechService reads from the microphone.
 */
internal class VoiceRecordingBenchmark(private val context: Context, private val protocol: JSONObject) {
    private val rate = protocol.getInt("sample_rate")
    private val chunkBytes = protocol.getInt("chunk_bytes")

    private class Clip(val file: String, val voice: String, val text: String, val expected: String?, val pcm: ShortArray)

    /** Runs every clip in every condition; [progress] receives (done, total). Returns per-file rows. */
    fun run(modelDir: File, stop: () -> Boolean, progress: (Int, Int) -> Unit): JSONObject {
        val clips = loadClips()
        val voices = protocol.getJSONArray("voices").let { a -> List(a.length()) { a.getString(it) } }
        val babbleTexts = protocol.getJSONArray("babble_sentences").let { a -> List(a.length()) { a.getString(it) }.toSet() }
        val conditions = protocol.getJSONArray("conditions")
        val random = Random(protocol.getLong("seed"))
        val total = clips.size * conditions.length()
        val loads = JSONArray()
        repeat(4) {
            val start = SystemClock.elapsedRealtimeNanos()
            Model(modelDir.absolutePath).close()
            loads.put(msSince(start))
        }
        val rows = JSONArray()
        Model(modelDir.absolutePath).use { model ->
            val grammar = VoiceCommand.grammarJson()
            var done = 0
            for (voice in voices) {
                // Background talkers are the other voices saying the non-command sentences.
                val bank = clips.filter { it.voice != voice && it.text in babbleTexts }.map { it.pcm }
                for (clip in clips.filter { it.voice == voice }) {
                    for (c in 0 until conditions.length()) {
                        check(!stop()) { "Stopped" }
                        val condition = conditions.getJSONObject(c)
                        val mixed = compose(clip.pcm, condition, random, bank)
                        rows.put(decode(model, grammar, mixed).put("file", "${condition.getString("key")}/${clip.file.substringAfter('/')}")
                            .put("condition", condition.getString("key")).put("voice", voice).put("text", clip.text)
                            .put("expected", clip.expected ?: JSONObject.NULL)
                            .put("speech_start_s", protocol.getDouble("lead_silence_s"))
                            .put("speech_end_s", protocol.getDouble("lead_silence_s") + clip.pcm.size.toDouble() / rate))
                        progress(++done, total)
                    }
                }
            }
        }
        return JSONObject().put("model_load_ms", loads).put("results", rows)
    }

    private fun decode(model: Model, grammar: String, pcm: ByteArray): JSONObject {
        val createStart = SystemClock.elapsedRealtimeNanos()
        return Recognizer(model, rate.toFloat(), grammar).use { recognizer ->
            val createMs = msSince(createStart)
            val events = JSONArray()
            var computeNs = 0L
            var maxChunkMs = 0.0
            var offset = 0
            while (offset < pcm.size) {
                val length = min(chunkBytes, pcm.size - offset)
                val chunk = pcm.copyOfRange(offset, offset + length)
                offset += length
                val start = SystemClock.elapsedRealtimeNanos()
                val text = if (recognizer.acceptWaveForm(chunk, length)) recognizer.result else null
                val elapsed = SystemClock.elapsedRealtimeNanos() - start
                computeNs += elapsed
                maxChunkMs = maxOf(maxChunkMs, elapsed / 1e6)
                if (text != null) events.put(event(text, offset, elapsed, "result"))
            }
            val start = SystemClock.elapsedRealtimeNanos()
            val finalText = recognizer.finalResult
            val elapsed = SystemClock.elapsedRealtimeNanos() - start
            computeNs += elapsed
            events.put(event(finalText, offset, elapsed, "final"))
            JSONObject().put("audio_s", pcm.size / 2.0 / rate).put("recognizer_create_ms", createMs)
                .put("compute_ms", computeNs / 1e6).put("max_chunk_ms", maxChunkMs).put("events", events)
        }
    }

    private fun event(json: String, bytesFed: Int, elapsedNs: Long, kind: String) = JSONObject()
        .put("kind", kind).put("text", JSONObject(json).optString("text"))
        .put("command", VoiceCommand.fromVoskResult(json)?.name ?: JSONObject.NULL)
        .put("audio_pos_s", bytesFed / 2.0 / rate).put("compute_ms", elapsedNs / 1e6)

    /** Same mixing as scripts/voice_benchmark.py: silence around the speech, noise at a fixed SNR, peak limit. */
    private fun compose(speech: ShortArray, condition: JSONObject, random: Random, bank: List<ShortArray>): ByteArray {
        val lead = (protocol.getDouble("lead_silence_s") * rate).toInt()
        val tail = (protocol.getDouble("tail_silence_s") * rate).toInt()
        val total = lead + speech.size + tail
        val signal = DoubleArray(total)
        for (i in speech.indices) signal[lead + i] = speech[i].toDouble()
        when (condition.optString("noise")) {
            "white" -> addNoise(signal, speech, DoubleArray(total) { random.nextGaussian() }, condition.getDouble("snr_db"))
            "babble" -> {
                val noise = DoubleArray(total)
                val talkers = bank.toMutableList().also { java.util.Collections.shuffle(it, random) }.take(condition.getInt("talkers"))
                for (talker in talkers) {
                    val start = random.nextInt(talker.size)
                    for (i in 0 until total) noise[i] += talker[(start + i) % talker.size].toDouble()
                }
                addNoise(signal, speech, noise, condition.getDouble("snr_db"))
            }
        }
        val peak = signal.maxOf { abs(it) }
        val gain = if (peak > 0) min(1.0, 30000 / peak) else 1.0
        val out = ByteBuffer.allocate(total * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (v in signal) out.putShort((v * gain).roundToInt().toShort())
        return out.array()
    }

    private fun addNoise(signal: DoubleArray, speech: ShortArray, noise: DoubleArray, snrDb: Double) {
        val scale = rms(speech.map { it.toDouble() }) / (rms(noise.asList()) * 10.0.pow(snrDb / 20))
        for (i in signal.indices) signal[i] += noise[i] * scale
    }

    private fun rms(values: List<Double>) = sqrt(values.sumOf { it * it } / maxOf(values.size, 1))

    private fun loadClips(): List<Clip> {
        val speech = protocol.getJSONArray("speech")
        return List(speech.length()) { i ->
            val item = speech.getJSONObject(i)
            val bytes = context.assets.open("voice_benchmark/" + item.getString("file")).use { it.readBytes() }
            check(researchSha(bytes) == item.getString("sha256")) { "Bundled speech hash mismatch" }
            Clip(item.getString("file"), item.getString("voice"), item.getString("text"),
                if (item.isNull("expected")) null else item.getString("expected"), pcm(bytes))
        }
    }

    /** 16-bit PCM samples from a WAV file. */
    private fun pcm(bytes: ByteArray): ShortArray {
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        var position = 12
        while (position + 8 <= bytes.size) {
            val size = buffer.getInt(position + 4)
            if (String(bytes, position, 4, Charsets.US_ASCII) == "data") {
                val data = ByteBuffer.wrap(bytes, position + 8, size).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                return ShortArray(data.remaining()).also { data.get(it) }
            }
            position += 8 + size + (size and 1)
        }
        error("No data chunk")
    }

    private fun msSince(start: Long) = (SystemClock.elapsedRealtimeNanos() - start) / 1e6
}

internal fun researchSha(bytes: ByteArray): String =
    java.security.MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
