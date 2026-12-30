"""TypedDict definitions for Vapi end-of-call webhook payloads.

These types represent the structure of data sent by Vapi when a call ends.
"""

from typing import Any, Literal, TypedDict


class VapiCustomer(TypedDict, total=False):
    """Customer information from the call."""

    number: str
    """Customer phone number."""

    name: str
    """Customer name."""


class VapiToolCallFunction(TypedDict):
    """Function details in a tool call."""

    name: str
    """Name of the function."""

    arguments: str
    """JSON-stringified arguments."""


class VapiToolCall(TypedDict):
    """Tool call made by the assistant.

    In `VapiMessage.toolCalls` and in `VapiMessage.tool_calls`.
    """

    id: str
    """Unique ID for this tool call."""

    type: Literal["function"]
    """Type of tool (usually "function")."""

    function: VapiToolCallFunction
    """Function details."""


class VapiMessage(TypedDict, total=False):
    """Message in the conversation.

    Vapi documents `role`, `message`, `time` and `endTime`, with `toolCalls` on
    a tool call and `toolCallId`, `name` and `result` on its result. The
    OpenAI-style names (`content`, `tool_calls`, `tool_call_id`) are read too.
    """

    role: Literal["system", "user", "bot", "assistant", "tool_calls", "tool_call_result", "tool", "function"]
    """Role of the message sender."""

    message: str
    """Message text (Vapi's name for it)."""

    content: str
    """Message content."""

    name: str
    """Tool/function name (for tool/function roles)."""

    tool_call_id: str
    """Tool call ID (for tool result messages)."""

    tool_calls: list[VapiToolCall]
    """Tool calls made by the assistant."""

    toolCalls: list[VapiToolCall]
    """Tool calls made by the assistant (Vapi's name for them)."""

    toolCallId: str
    """Tool call ID, on a tool result (Vapi's name for it)."""

    result: str
    """What the tool returned, on a tool result."""

    time: float
    """When the message started, in epoch milliseconds."""

    endTime: float
    """When the message ended, in epoch milliseconds."""

    secondsFromStart: float
    """Seconds from the start of the call."""

    timestamp: float
    """Timestamp of the message."""


class VapiNode(TypedDict, total=False):
    """Workflow node (for squad/workflow calls)."""

    id: str
    """Node identifier."""

    name: str
    """Node name/type."""

    messages: list[VapiMessage]
    """Messages within this node."""

    variables: dict[str, Any]
    """Variables set in this node."""


class VapiTransferDestination(TypedDict, total=False):
    """Where a call was transferred."""

    type: str
    """"number", "sip" or "assistant"."""

    number: str
    """Phone number, for a number destination."""

    sipUri: str
    """SIP URI, for a SIP destination."""

    assistantName: str
    """Assistant, for an assistant destination."""

    name: str
    """Name of the destination, for reference."""


class VapiTransfer(TypedDict, total=False):
    """Transfer record.

    Vapi documents `destination`, `mode`, `status` and `transcript`. The
    assistant names are of the older squad transfer shape.
    """

    destination: VapiTransferDestination
    """Where the call was transferred."""

    mode: str
    """Transfer mode, such as "blind-transfer"."""

    transcript: str
    """Transcript or announcement of the transfer."""

    fromAssistant: str
    """Source assistant identifier."""

    toAssistant: str
    """Destination assistant identifier."""

    status: str
    """Transfer status."""

    timestamp: float
    """Timestamp of the transfer."""


class VapiTurnLatency(TypedDict, total=False):
    """Latency data for a single turn."""

    turnIndex: int
    """Turn index."""

    modelLatency: float
    """Model latency in milliseconds."""

    voiceLatency: float
    """Voice synthesis latency in milliseconds."""

    transcriberLatency: float
    """Transcriber latency in milliseconds."""

    endpointingLatency: float
    """Latency of deciding that the caller had finished, in milliseconds."""

    turnLatency: float
    """Total turn latency in milliseconds."""

    totalLatency: float
    """Total turn latency in milliseconds, in the older shape."""

    unmeasured: list[str]
    """Components whose latency here is not a real measurement."""

    startTime: float
    """Start timestamp."""

    endTime: float
    """End timestamp."""


class VapiPerformanceMetrics(TypedDict, total=False):
    """Performance metrics from the call."""

    turnLatencies: list[VapiTurnLatency]
    """Per-turn latency measurements."""


class VapiCallArtifact(TypedDict, total=False):
    """Call artifact containing conversation data and metrics."""

    messages: list[VapiMessage]
    """Full conversation message history."""

    messagesOpenAIFormatted: list[dict[str, Any]]
    """Messages in OpenAI format."""

    nodes: list[VapiNode]
    """Workflow nodes (for squad/workflow calls)."""

    variables: dict[str, Any]
    """Variables set during the call."""

    transfers: list[VapiTransfer]
    """Squad transfer records."""

    performanceMetrics: VapiPerformanceMetrics
    """Performance metrics including turn latencies."""


class VapiCost(TypedDict):
    """Cost breakdown entry."""

    type: str
    """Type of cost (e.g., "model", "transcriber", "voice", "tts", "stt")."""

    cost: float
    """Cost amount."""


class VapiCostWithDetails(VapiCost, total=False):
    """Cost breakdown entry with optional details."""

    details: dict[str, Any]
    """Additional details."""


class VapiAnalysis(TypedDict, total=False):
    """Analysis data from Vapi call."""

    summary: str
    """Summary of the call."""

    structuredData: dict[str, Any]
    """Structured data extracted from the call."""

    successEvaluation: str
    """Success evaluation result."""


class VapiTranscriptEntry(TypedDict, total=False):
    """Transcript entry in the real VAPI format (uses 'message' not 'content')."""

    role: str
    """Role of the speaker."""

    message: str
    """Message content (real VAPI format uses 'message' instead of 'content')."""


class VapiCall(TypedDict, total=False):
    """Vapi call object containing all call data."""

    id: str
    """Unique call identifier."""

    assistantId: str
    """Assistant identifier."""

    status: str
    """Call status (e.g., 'ended')."""

    duration: float
    """Call duration in seconds."""

    endedReason: str
    """Reason the call ended."""

    cost: float
    """Total cost of the call."""

    startedAt: str
    """ISO timestamp when the call started."""

    endedAt: str
    """ISO timestamp when the call ended."""

    customer: VapiCustomer
    """Customer information."""

    artifact: VapiCallArtifact
    """Call artifact containing messages, transfers, and metrics."""

    analysis: VapiAnalysis
    """Analysis data from the call."""

    costs: list[VapiCost]
    """Cost breakdown by component."""


class VapiWebhookPayload(TypedDict, total=False):
    """Root webhook payload from Vapi."""

    type: str
    """Type of webhook event."""

    call: VapiCall
    """The call data (present in end-of-call-report)."""


class VapiEndOfCallReport(TypedDict):
    """Complete Vapi end-of-call report webhook payload."""

    type: Literal["end-of-call-report"]
    """Always "end-of-call-report" for this webhook type."""

    call: VapiCall
    """The call data."""


class VapiMessagePayload(TypedDict, total=False):
    """The real VAPI message object (inside the webhook wrapper)."""

    type: str
    """Type of webhook event (e.g., 'end-of-call-report')."""

    call: VapiCall
    """The call data."""

    transcript: Any
    """Transcript as string or list of {role, message} entries."""

    summary: str
    """Call summary."""

    structuredData: dict[str, Any]
    """Structured data extracted from the call."""

    analysis: VapiAnalysis
    """Analysis data."""

    artifact: VapiCallArtifact
    """Call artifact."""

    startedAt: str
    """ISO timestamp when the call started."""

    endedAt: str
    """ISO timestamp when the call ended."""

    endedReason: str
    """Reason the call ended."""

    customer: VapiCustomer
    """Customer information."""

    destination: VapiTransferDestination
    """Where the call was transferred, if it was."""

    cost: float
    """Total cost of the call."""

    costs: list[VapiCost]
    """Cost breakdown by component."""

    recordingUrl: str
    """URL to the call recording."""

    stereoRecordingUrl: str
    """URL to the stereo call recording."""

    compliance: dict[str, Any]
    """Compliance data."""


class VapiRealWebhookPayload(TypedDict, total=False):
    """Real VAPI webhook payload with message wrapper."""

    message: VapiMessagePayload
    """The message object wrapping the actual payload."""


class ExtractedTurn(TypedDict, total=False):
    """Extracted turn data for span creation."""

    index: int
    """Turn index."""

    userMessage: VapiMessage
    """User message that prompted this turn."""

    assistantMessage: VapiMessage
    """Assistant response."""

    timing: VapiTurnLatency
    """Timing data if available."""


class ExtractedToolCall(TypedDict, total=False):
    """Extracted tool call data for span creation."""

    name: str
    """Tool/function name."""

    id: str
    """Tool call ID."""

    parameters: str
    """Parameters passed to the tool."""

    result: str
    """Result from the tool."""

    index: int
    """Index in the conversation."""


class TimelineEntry(TypedDict, total=False):
    """One thing that was said or done in the call."""

    kind: Literal["user", "turn", "tool_call", "tool_result"]
    """A caller message, an assistant turn, a tool call or a tool result."""

    content: str
    """Its text. For a tool result, what the tool returned."""

    time: Any
    """When it started, as the report states it. Not validated."""

    end_time: Any
    """When it ended, as the report states it. Not validated."""

    turn: ExtractedTurn
    """The assistant turn."""

    tool_call: ExtractedToolCall
    """The tool call."""

    tool_call_id: str
    """The call a tool result answers."""

    name: str
    """The tool a result is from."""


class ProcessVapiOptions(TypedDict, total=False):
    """Options for process_vapi_end_of_call_report."""

    conversation_id: str
    """Override the conversation ID (defaults to call.id)."""

    user_id: str
    """Override the user ID (defaults to customer.number)."""
