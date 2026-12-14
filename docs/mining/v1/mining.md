---
title: statecharts.mining.v1
description: API Specification for the statecharts.mining.v1 package.
---

<a name="mining-proto"></a><p align="right"><a href="#top">Top</a></p>

<!-- begin services -->

<!-- begin services -->



<a name="statecharts-mining-v1-EventLog"></a>

### EventLog

EventLog groups observations into traces or records a flat stream.




| Field | Type | Description |
| ----- | ---- | ----------- |
| id |string|   |
| name |string|   |
| traces[] |[TraceReference](#statecharts-mining-v1-TraceReference)|   |
| observations[] |[Observation](#statecharts-mining-v1-Observation)|   |




 <!-- end nested messages -->

 <!-- end nested enums -->




<a name="statecharts-mining-v1-TraceReference"></a>

### TraceReference

TraceReference identifies a trace by URI or embeds it in the log.




| Field | Type | Description |
| ----- | ---- | ----------- |
| id |string|   |
| case_id |string|   |
| uri |string|   |
| checksum |string|   |
| checksum_algorithm |string|   |
| metadata |Struct|   |
|<tr><td colspan=2>Union field `trace`. Field 6 is used for execution traces in other producers.   `trace` can be only one of the following:</td></tr>|
| observation_trace |[ObservationTrace](#statecharts-mining-v1-ObservationTrace)|   |





 <!-- end nested messages -->

 <!-- end nested enums -->




<a name="statecharts-mining-v1-ObservationTrace"></a>

### ObservationTrace

ObservationTrace records observations in the order they occurred.




| Field | Type | Description |
| ----- | ---- | ----------- |
| observations[] |[Observation](#statecharts-mining-v1-Observation)|   |




 <!-- end nested messages -->

 <!-- end nested enums -->




<a name="statecharts-mining-v1-Observation"></a>

### Observation

Observation records what a system exposed at one step of a case.




| Field | Type | Description |
| ----- | ---- | ----------- |
| id |string|   |
| observed_at |Timestamp|   |
| sequence |uint64|  Increasing within a case. Gaps are allowed.  |
| case_id |string|   |
| observed_states[] |string|   |
| observed_event |string|   |
| attributes |Struct| A replay can store event parameters under "event" and the observed results under "observe". Both are maps keyed by name.   |




 <!-- end nested messages -->

 <!-- end nested enums -->


 <!-- end messages -->

<!-- begin file-level enums -->
 <!-- end file-level enums -->

<!-- begin file-level extensions -->
 <!-- end file-level extensions -->

