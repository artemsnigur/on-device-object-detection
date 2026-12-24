package com.louistrls.yolomini

import org.json.JSONArray
import org.json.JSONObject

/** On-phone summary of a voice benchmark run; the ZIP keeps every frame and recording result. */
internal object VoiceBenchmarkSummary {
    private val singleWords = setOf("nest", "repair", "photo")

    private fun median(values: List<Double>) = values.sorted().let { (it[(it.size - 1) / 2] + it[it.size / 2]) / 2 }

    fun create(runId: String, blocks: JSONArray, frames: List<JSONObject>, recordings: JSONObject, end: JSONObject): JSONObject {
        val detection = JSONArray()
        for (voiceOn in listOf(false, true)) {
            val chosen = (0 until blocks.length()).map { blocks.getJSONObject(it) }.filter { it.getBoolean("voice") == voiceOn }
            if (chosen.isEmpty()) continue
            val ids = chosen.map { it.getInt("block") }.toSet()
            val times = frames.filter { it.getInt("block") in ids }.map { it.getLong("processing_ns") / 1e6 }
            val seconds = chosen.sumOf { it.getDouble("seconds") }
            val cpuMs = chosen.sumOf { it.getJSONObject("after").getLong("process_cpu_ms") - it.getJSONObject("before").getLong("process_cpu_ms") }
            detection.put(JSONObject().put("voice", if (voiceOn) "on" else "off").put("blocks", chosen.size).put("seconds", seconds)
                .put("frames", times.size).put("fps", times.size / seconds)
                .put("processing_ms_median", if (times.isEmpty()) 0.0 else researchPercentile(times, .5))
                .put("process_cpu_percent_one_core", 100 * cpuMs / (seconds * 1000)))
        }
        val byCondition = linkedMapOf<String, IntArray>() // commands, correct, missed, wrong, negatives, ft, ft_sentences, ft_single
        val delays = mutableMapOf<String, MutableList<Double>>()
        val rows = recordings.getJSONArray("results")
        for (i in 0 until rows.length()) {
            val row = rows.getJSONObject(i)
            val condition = row.getString("condition")
            val counts = byCondition.getOrPut(condition) { IntArray(8) }
            val events = row.getJSONArray("events")
            val commands = (0 until events.length()).map { events.getJSONObject(it) }.filter { !it.isNull("command") }
            if (row.isNull("expected")) {
                counts[4]++
                if (commands.isNotEmpty()) { counts[5]++; if (row.getString("text") in singleWords) counts[7]++ else counts[6]++ }
            } else {
                counts[0]++
                val expected = row.getString("expected")
                when {
                    commands.size == 1 && commands[0].getString("command") == expected -> {
                        counts[1]++
                        if (commands[0].getString("kind") == "result")
                            delays.getOrPut(condition) { mutableListOf() }.add(commands[0].getDouble("audio_pos_s") - row.getDouble("speech_end_s"))
                    }
                    commands.isEmpty() -> counts[2]++
                    else -> counts[3]++
                }
            }
        }
        val conditions = JSONObject()
        for ((key, c) in byCondition) conditions.put(key, JSONObject().put("commands", c[0]).put("correct", c[1]).put("missed", c[2])
            .put("wrong", c[3]).put("negatives", c[4]).put("false_triggers", c[5]).put("false_triggers_sentences", c[6])
            .put("false_triggers_single_words", c[7])
            .put("endpoint_delay_s_median", delays[key]?.let { median(it) } ?: JSONObject.NULL))
        val rtf = (0 until rows.length()).map { rows.getJSONObject(it) }.map { it.getDouble("compute_ms") / 1000 / it.getDouble("audio_s") }
        return JSONObject().put("run_id", runId).put("detection", detection).put("recordings", conditions)
            .put("recordings_files", rows.length()).put("real_time_factor_median", researchPercentile(rtf, .5))
            .put("model_load_ms", recordings.getJSONArray("model_load_ms")).put("finished", end)
    }
}
