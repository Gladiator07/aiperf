# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adapters that convert third-party benchmark formats into graph ParsedGraph.

Each format adapter exposes a `from_X(path)` callable for direct use, and every
adapter class is registered under the `graph_adapter` plugin category. The
canonical native graph format has no adapter class: it is read directly by
``parser.parse_native``.
"""

from aiperf.dataset.graph.adapters.dynamo.trace import DynamoTraceAdapter
from aiperf.dataset.graph.adapters.protocols import GraphAdapterProtocol

__all__ = [
    "DynamoTraceAdapter",
    "GraphAdapterProtocol",
]
