"""Block-level server upstreams: messages / chat / responses.

Each backend lives in its own module (messages.py, chat.py, responses.py)
sharing :mod:`.core` (the ServerUpstream protocol + _DelegatingServerUpstream
mixin). This package facade re-exports the lot.

Distinct from :mod:`anyharness.adapters.upstream.samplingupstream` (token-level
TITO: sglang/completions/mint/tinker, which return output token ids + logprobs).
"""

from anyharness.adapters.upstream.serverupstream.core import (
    ServerUpstream,
    _DelegatingServerUpstream,
)
from anyharness.adapters.upstream.serverupstream.messages import (
    MessagesUpstream,
    _parse_messages_json,
    _consume_messages_sse,
)
from anyharness.adapters.upstream.serverupstream.chat import (
    ChatUpstream,
    _nest_tools,
)
from anyharness.adapters.upstream.serverupstream.responses import (
    ResponsesUpstream,
)

__all__ = [
    "ServerUpstream",
    "_DelegatingServerUpstream",
    "MessagesUpstream",
    "_parse_messages_json",
    "_consume_messages_sse",
    "ChatUpstream",
    "_nest_tools",
    "ResponsesUpstream",
]
