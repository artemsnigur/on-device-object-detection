package com.louistrls.yolomini

// data model : defining what a task means
data class MaintenanceTask(
    val description: String,
    val targetClasses: List<String>
)

// List of tasks, based on the Register.doc maintenance form
val taskPlaylist = listOf(
    MaintenanceTask(
        description = "Task 1 : Check presence of pantograph structure",
        targetClasses = listOf("PANTOGRAPH STRUCTURE")
    ),
    MaintenanceTask(
        description = "Task 2 : Check presence of pantograph brushes",
        targetClasses = listOf("PANTOGRAPH BRUSHES")
    ),
    MaintenanceTask(
        description = "Task 3 : Check the state of cleanliness of the brushes",
        targetClasses = listOf("UNCLEANED BRUSHES", "CLEANED BRUSHES")
    ),
    MaintenanceTask(
        description = "Task 4 : Check contact play between pantographers disconnectors and ground",
        targetClasses = listOf("GROUND CONNECTOR")
    )
)