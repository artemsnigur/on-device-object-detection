package com.louistrls.yolomini

/**
 * Hands-free commands. Each command lists the exact phrases that trigger it.
 * Phrases must use words from the Vosk model vocabulary (English small model).
 */
enum class VoiceCommand(val phrases: List<String>) {
    NEXT(listOf("next step", "next")),
    PREVIOUS(listOf("previous step", "go back")),
    CONFIRM(listOf("confirm step", "confirm")),
    PHOTO(listOf("take photo")),
    REPEAT(listOf("repeat step", "repeat")),
    VALIDATION_ON(listOf("validation on")),
    VALIDATION_OFF(listOf("validation off")),
    FILTER_ON(listOf("filter on")),
    FILTER_OFF(listOf("filter off"));

    companion object {
        private const val UNKNOWN = "[unk]"
        private val byPhrase = entries.flatMap { command -> command.phrases.map { it to command } }.toMap()
        private val textField = Regex("\"text\"\\s*:\\s*\"([^\"]*)\"")

        /**
         * Restricts the recognizer to the command phrases. "[unk]" absorbs any other speech,
         * so ordinary conversation is not forced onto the nearest command.
         */
        fun grammarJson(): String =
            (byPhrase.keys + UNKNOWN).joinToString(",", "[", "]") { "\"$it\"" }

        /** A command is accepted only when the whole utterance is one command phrase. */
        fun fromText(text: String): VoiceCommand? =
            byPhrase[text.trim().lowercase().replace(Regex("\\s+"), " ")]

        /** Parses a Vosk result such as {"text" : "next step"}. */
        fun fromVoskResult(json: String): VoiceCommand? =
            textField.find(json)?.groupValues?.get(1)?.let(::fromText)
    }
}
