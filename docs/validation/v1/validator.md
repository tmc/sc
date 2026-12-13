---
title: statecharts.validation.v1
description: API Specification for the statecharts.validation.v1 package.
---

<a name="validator-proto"></a><p align="right"><a href="#top">Top</a></p>

<!-- begin services -->


<a name="statecharts-validation-v1-SemanticValidator"></a>

### SemanticValidator

SemanticValidator service provides methods to validate statecharts and traces.
It applies semantic validation rules to ensure correctness of statechart definitions.



| Method Name | Request Type | Response Type | Description |
| ----------- | ------------ | ------------- | ------------|
| ValidateChart | [ValidateChartRequest](#statecharts-validation-v1-ValidateChartRequest) | [ValidateChartResponse](#statecharts-validation-v1-ValidateChartResponse) | ValidateChart validates a statechart definition against semantic rules.   |
| ValidateTrace | [ValidateTraceRequest](#statecharts-validation-v1-ValidateTraceRequest) | [ValidateTraceResponse](#statecharts-validation-v1-ValidateTraceResponse) | ValidateTrace validates a statechart and a trace of machine states.   |



<!-- begin services -->



<a name="statecharts-validation-v1-ValidateChartRequest"></a>

### ValidateChartRequest

ValidateChartRequest is the request message for validating a statechart.
It contains the statechart to validate and an optional list of rules to ignore.




| Field | Type | Description |
| ----- | ---- | ----------- |
| chart |[Statechart](./statecharts.md#statecharts-v1-Statechart)|  The statechart to validate.  |
| ignore_rules[] |[RuleId](#statecharts-validation-v1-RuleId)|  Optional list of rules to ignore during validation.  |




 <!-- end nested messages -->

 <!-- end nested enums -->




<a name="statecharts-validation-v1-ValidateTraceRequest"></a>

### ValidateTraceRequest

ValidateTraceRequest is the request message for validating a trace.
It contains the statechart and trace to validate, and an optional list of rules to ignore.




| Field | Type | Description |
| ----- | ---- | ----------- |
| chart |[Statechart](./statecharts.md#statecharts-v1-Statechart)|  The statechart definition.  |
| trace[] |[Machine](./statecharts.md#statecharts-v1-Machine)|  The trace of machine states to validate.  |
| ignore_rules[] |[RuleId](#statecharts-validation-v1-RuleId)|  Optional list of rules to ignore during validation.  |




 <!-- end nested messages -->

 <!-- end nested enums -->




<a name="statecharts-validation-v1-ValidateChartResponse"></a>

### ValidateChartResponse

ValidateChartResponse is the response message for chart validation.
It contains a status and a list of violations found during validation.




| Field | Type | Description |
| ----- | ---- | ----------- |
| status |Status|  The overall validation status.  |
| violations[] |[Violation](#statecharts-validation-v1-Violation)|  List of violations found, if any.  |




 <!-- end nested messages -->

 <!-- end nested enums -->




<a name="statecharts-validation-v1-ValidateTraceResponse"></a>

### ValidateTraceResponse

ValidateTraceResponse is the response message for trace validation.
It contains a status and a list of violations found during validation.




| Field | Type | Description |
| ----- | ---- | ----------- |
| status |Status|  The overall validation status.  |
| violations[] |[Violation](#statecharts-validation-v1-Violation)|  List of violations found, if any.  |




 <!-- end nested messages -->

 <!-- end nested enums -->




<a name="statecharts-validation-v1-Violation"></a>

### Violation

Violation represents a rule violation found during validation.
It includes the rule that was violated, the severity, a message, and optional location hints.




| Field | Type | Description |
| ----- | ---- | ----------- |
| rule |[RuleId](#statecharts-validation-v1-RuleId)|  The rule that was violated.  |
| severity |[Severity](#statecharts-validation-v1-Severity)|  The severity of the violation.  |
| message |string|  A human-readable message describing the violation.  |
| xpath[] |string|  Location hints (optional).  |




 <!-- end nested messages -->

 <!-- end nested enums -->


 <!-- end messages -->

<!-- begin file-level enums -->


<a name="statecharts-validation-v1-Severity"></a>

### Severity
Severity defines the severity level of a validation violation.



| Name | Number | Description |
| ---- | ------ | ----------- |
| SEVERITY_UNSPECIFIED | 0 |  Unspecified severity.  |
| INFO | 1 |  Informational message, not a violation.  |
| WARNING | 2 |  Warning, potentially problematic but not critical.  |
| ERROR | 3 |  Error, severe violation that must be fixed.  |




<a name="statecharts-validation-v1-RuleId"></a>

### RuleId
RuleId identifies specific validation rules for statecharts.



| Name | Number | Description |
| ---- | ------ | ----------- |
| RULE_UNSPECIFIED | 0 |  Unspecified rule.  |
| UNIQUE_STATE_LABELS | 1 |  All state labels must be unique.  |
| SINGLE_DEFAULT_CHILD | 2 |  XOR composite states must have exactly one default child.  |
| BASIC_HAS_NO_CHILDREN | 3 |  Basic states cannot have children.  |
| COMPOUND_HAS_CHILDREN | 4 |  Compound states must have children.  |
| DETERMINISTIC_TRANSITION_SELECTION | 5 |  Transition selection must be deterministic.  |
| NO_EVENT_BROADCAST_CYCLES | 6 |  Event broadcast must not create cycles.  |
| HISTORY_STATES_WELL_FORMED | 7 | Extended validation rules for enhanced statechart features  History states must be properly configured.  |
| PSEUDO_STATES_WELL_FORMED | 8 |  Pseudo-states must follow structural rules.  |
| FORK_JOIN_BALANCED | 9 |  Fork and join pseudo-states must be balanced.  |
| CHOICE_GUARDS_COMPLETE | 10 |  Choice pseudo-states must have complete guard coverage.  |
| TIMEOUT_EVENTS_UNIQUE | 11 |  Timeout events must have unique labels within scope.  |
| ACTION_EXPRESSIONS_VALID | 12 |  Action expressions must be syntactically valid.  |
| GUARD_EXPRESSIONS_VALID | 13 |  Guard expressions must be syntactically valid.  |
| EVENT_PARAMETERS_CONSISTENT | 14 |  Event parameters must be consistent across usage.  |
| INTERNAL_TRANSITIONS_VALID | 15 |  Internal transitions must not cross state boundaries.  |
| COMPLETION_TRANSITIONS_VALID | 16 |  Completion transitions must be properly structured.  |
| INVARIANTS_SATISFIABLE | 17 |  State invariants must be satisfiable.  |
| HISTORY_DEFAULTS_VALID | 18 |  History default states must be valid children.  |
| RECONCILING_C1_NO_COMPLETION_TRANSITIONS | 19 | Constraints from Eshuis, "Reconciling statechart semantics" (2009).  C1: no completion transitions.  |
| RECONCILING_C2_ACYCLIC_TRIGGERING | 20 |  C2: no indirect self-triggering.  |
| RECONCILING_C3_NO_EXTERNAL_INTERNAL_CONFLICT | 21 |  C3: external/internal transitions do not conflict.  |
| RECONCILING_C4_TRIGGERS_ARE_CONSISTENT | 22 |  C4: transitions only trigger consistent transitions.  |
| RECONCILING_C5_TOUCHED_INTERNAL_PRECONDITION | 23 |  C5: touched internal transitions satisfy trigger consistency precondition.  |
| RECONCILING_C6_CONSISTENT_TRIGGERS_STAY_CONSISTENT | 24 |  C6: triggers of consistent transitions remain consistent.  |
| RECONCILING_C7_NO_COMPLETION_CYCLES | 25 |  C7: no cycle of completion transitions.  |
| RECONCILING_C8_NO_COMPLETION_TOUCHES_INTERNAL | 26 |  C8: completion transitions do not touch internal transitions.  |
| RECONCILING_C9_NO_EXTERNAL_COMPLETION_CONFLICT | 27 |  C9: external/completion transitions do not conflict.  |
| RECONCILING_C10_NO_COMPLETION_INTERNAL_CONFLICT | 28 |  C10: completion/internal transitions do not conflict.  |
| RECONCILING_C11_CONFLICTING_COMPLETIONS_SHARE_SOURCES | 29 |  C11: conflicting completion transitions have same sources.  |
| RECONCILING_C12_ACYCLIC_PREC_RELATION | 30 |  C12: precedence relation is acyclic.  |
| RECONCILING_C13_EQUAL_PRIORITY_SHAPE | 31 |  C13: conflicting transitions with same trigger have same sources and scope.  |
| RECONCILING_C14_SINGLE_GENERATED_EVENT | 32 |  C14: each transition generates at most one event.  |
| RECONCILING_C15_CONSISTENT_SAME_TRIGGER_SAME_OUTPUT | 33 |  C15: consistent transitions with same trigger generate same event.  |
| RECONCILING_C16_COMPLETION_NOT_CONSISTENT_WITH_INTERNAL | 34 |  C16: completion/internal transitions are inconsistent.  |
| RECONCILING_C17_UML_INTERNAL_PRIORITY | 35 |  C17: UML gives internal events priority over external events.  |


 <!-- end file-level enums -->

<!-- begin file-level extensions -->
 <!-- end file-level extensions -->

