#!/usr/bin/env bash
# Generate protobuf Python stubs from cmtip_service.proto
# Run from repo root:  ./scripts/gen_proto.sh
#
# Prerequisites: pip install grpcio-tools

set -euo pipefail

PROTO_FILE="cmitp_service.proto"
OUT_DIR="."

if [ ! -f "$PROTO_FILE" ]; then
    echo "ERROR: $PROTO_FILE not found. Run from repo root." >&2
    exit 1
fi

python3 -m grpc_tools.protoc \
    -I. \
    --python_out="$OUT_DIR" \
    --grpc_python_out="$OUT_DIR" \
    "$PROTO_FILE"

echo "Generated: cmtip_service_pb2.py, cmtip_service_pb2_grpc.py"
