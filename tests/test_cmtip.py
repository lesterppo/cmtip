"""
CMTIP Test Suite
================
Comprehensive pytest-based tests for the Cross-Model Tensor Interoperability Protocol.

Run:
    cd /path/to/cmtip && python -m pytest tests/ -v
    or:  python -m pytest tests/ -v --tb=short
"""

import sys
import os
import json
import tempfile
import time

import numpy as np
import pytest

# Ensure cmtip package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cmtip import (
    TensorPacket,
    TensorDtype,
    CrossModelAdapter,
    CmtipBus,
    SyntheticEmbeddingBackend,
    TensorVocabulary,
    EmbeddingBackend,
    PacketRouter,
    RoutingPolicy,
    pack_v2,
    unpack_v2,
    reassemble_v2,
    compute_attention_entropy,
    create_penalty_tensor,
)


# ═══════════════════════════════════════════════════════════════
# TensorPacket Tests
# ═══════════════════════════════════════════════════════════════

class TestTensorPacket:
    """Core wire-format roundtrip tests."""

    @pytest.fixture
    def small_packet(self):
        return TensorPacket(
            source_id="test-src",
            target_id="test-tgt",
            tensor=np.array([1.0, 2.0, 3.0], dtype=np.float32),
            shape=(3,),
            concept_tags=["test"],
            confidence=0.95,
        )

    def test_pack_unpack_roundtrip(self, small_packet):
        """Basic pack → unpack must preserve tensor data."""
        data = small_packet.pack()
        unpacked = TensorPacket.unpack(data)
        assert np.allclose(small_packet.tensor, unpacked.tensor)
        assert unpacked.source_id == "test-src"
        assert unpacked.target_id == "test-tgt"
        assert unpacked.concept_tags == ["test"]
        assert abs(unpacked.confidence - 0.95) < 1e-6

    def test_v2_pack_unpack_roundtrip(self, small_packet):
        """V2 wire format with CRC checksum."""
        fragments = pack_v2(small_packet)
        assert len(fragments) == 1  # small tensor fits in one fragment
        unpacked = unpack_v2(fragments[0])
        assert np.allclose(small_packet.tensor, unpacked.tensor)

    def test_v2_reassemble(self, small_packet):
        """V2 reassembly for single-fragment packets."""
        fragments = pack_v2(small_packet)
        reassembled = reassemble_v2(fragments)
        assert np.allclose(small_packet.tensor, reassembled.tensor)

    def test_v2_multi_fragment(self):
        """V2 with a large tensor that needs fragmentation."""
        large = np.random.randn(20000).astype(np.float32)
        pkt = TensorPacket(
            source_id="big",
            target_id="big-tgt",
            tensor=large,
            shape=(20000,),
        )
        fragments = pack_v2(pkt, max_fragment_size=4096)
        assert len(fragments) > 1, f"Expected >1 fragments, got {len(fragments)}"
        reassembled = reassemble_v2(fragments)
        assert np.allclose(pkt.tensor, reassembled.tensor)

    def test_cosine_similarity_self(self):
        """A packet is perfectly similar to itself."""
        p = TensorPacket(
            source_id="x", target_id="y",
            tensor=np.array([1.0, 2.0, 3.0]), shape=(3,),
        )
        assert abs(p.cosine_similarity(p) - 1.0) < 1e-6

    def test_cosine_similarity_orthogonal(self):
        """Orthogonal vectors should have zero similarity."""
        p1 = TensorPacket(
            source_id="x", target_id="y",
            tensor=np.array([1.0, 0.0]), shape=(2,),
        )
        p2 = TensorPacket(
            source_id="x", target_id="y",
            tensor=np.array([0.0, 1.0]), shape=(2,),
        )
        assert abs(p1.cosine_similarity(p2)) < 1e-6

    def test_norm(self):
        p = TensorPacket(
            source_id="x", target_id="y",
            tensor=np.array([3.0, 4.0]), shape=(2,),
        )
        assert abs(p.norm - 5.0) < 1e-6


# ═══════════════════════════════════════════════════════════════
# EmbeddingBackend Tests
# ═══════════════════════════════════════════════════════════════

class TestEmbeddingBackend:
    """Backend initialization and validation."""

    def test_dim_type_validation(self):
        """Passing a non-int dim must raise TypeError."""
        with pytest.raises(TypeError, match="dim must be int"):
            SyntheticEmbeddingBackend("bad", "not-an-int")  # type: ignore

    def test_dim_type_validation_parent(self):
        """Parent class must also validate dim type."""
        with pytest.raises(TypeError, match="dim must be int"):
            EmbeddingBackend("bad", "also-string")  # type: ignore

    def test_synthetic_embed_output_shape(self):
        """Synthetic backend produces correct-dimension vectors."""
        backend = SyntheticEmbeddingBackend("test-model", 128)
        vec = backend.embed("hello world")
        assert isinstance(vec, np.ndarray)
        assert vec.shape == (128,)
        assert vec.dtype == np.float32

    def test_synthetic_embed_deterministic(self):
        """Same text → same vector."""
        backend = SyntheticEmbeddingBackend("test-model", 64)
        v1 = backend.embed("deterministic test")
        v2 = backend.embed("deterministic test")
        assert np.allclose(v1, v2)

    def test_synthetic_embed_different_models(self):
        """Different model seeds produce different spaces."""
        a = SyntheticEmbeddingBackend("a", 64, seed=1)
        b = SyntheticEmbeddingBackend("b", 64, seed=2)
        v_a = a.embed("same text")
        v_b = b.embed("same text")
        # Different models should not produce identical vectors
        assert not np.allclose(v_a, v_b)


# ═══════════════════════════════════════════════════════════════
# CrossModelAdapter Tests
# ═══════════════════════════════════════════════════════════════

class TestCrossModelAdapter:
    """Learned projection between embedding spaces."""

    def test_project_output_shape(self):
        """Projection maps d_A → d_B."""
        adapter = CrossModelAdapter(384, 768, "MiniLM", "MPNet")
        v = np.random.randn(384).astype(np.float32)
        proj = adapter.project(v)
        assert proj.shape == (768,)
        assert proj.dtype == np.float32

    def test_project_packet(self):
        """Projecting a packet preserves metadata while changing tensor."""
        adapter = CrossModelAdapter(128, 64, "src", "tgt")
        pkt = TensorPacket(
            source_id="src", target_id="tgt",
            tensor=np.random.randn(128).astype(np.float32),
            shape=(128,),
            concept_tags=["urgent"],
            confidence=0.8,
        )
        proj = adapter.project_packet(pkt)
        assert proj.shape == (64,)
        assert proj.concept_tags == ["urgent"]
        assert abs(proj.confidence - 0.8) < 1e-6

    def test_weight_deterministic(self):
        """Two adapters with same parameters get same initial weights."""
        a1 = CrossModelAdapter(384, 768, "MiniLM", "MPNet")
        a2 = CrossModelAdapter(384, 768, "MiniLM", "MPNet")
        assert np.allclose(a1.weight, a2.weight)

    def test_different_pairs_different_weights(self):
        """Different model pairs get different initial weights."""
        a1 = CrossModelAdapter(384, 768, "A", "B")
        a2 = CrossModelAdapter(384, 768, "C", "D")
        assert not np.allclose(a1.weight, a2.weight)


# ═══════════════════════════════════════════════════════════════
# CmtipBus Tests
# ═══════════════════════════════════════════════════════════════

class TestCmtipBus:
    """Bus registration, sending, and status."""

    @pytest.fixture
    def bus(self):
        b = CmtipBus()
        b.register_model(SyntheticEmbeddingBackend("model-a", 384, 1))
        b.register_model(SyntheticEmbeddingBackend("model-b", 768, 2))
        return b

    def test_register_model(self, bus):
        assert "model-a" in bus.models
        assert "model-b" in bus.models
        assert bus.sequences["model-a"] == 0

    def test_send_text(self, bus):
        pkt = bus.send("model-a", "model-b", text="hello from a")
        # After projection via adapter, source_id is decorated
        assert "model-a" in pkt.source_id
        assert "model-b" in pkt.target_id or pkt.target_id == "model-b"
        assert pkt.tensor.size > 0

    def test_send_unknown_source(self, bus):
        with pytest.raises(KeyError):
            bus.send("ghost", "model-b", text="boo")

    def test_penalty_mechanism(self, bus):
        """When entropy exceeds threshold, penalty tensor is created."""
        entropy = np.array([0.9, 0.85, 0.95])
        penalty = create_penalty_tensor(entropy, lambda_penalty=1.0)
        assert penalty is not None
        # Penalty should suppress high-entropy dimensions
        assert np.all(penalty <= 1.0)

    def test_bus_has_conversations(self, bus):
        assert bus.conversations == []
        bus.send("model-a", "model-b", text="msg1")
        assert len(bus.conversations) == 1

    def test_sequence_increments(self, bus):
        assert bus.sequences["model-a"] == 0
        bus.send("model-a", "model-b", text="msg1")
        assert bus.sequences["model-a"] == 1


# ═══════════════════════════════════════════════════════════════
# PacketRouter Tests
# ═══════════════════════════════════════════════════════════════

class TestPacketRouter:
    """Routing, priority queuing, TTL enforcement."""

    @pytest.fixture
    def router(self):
        return PacketRouter()

    @pytest.fixture
    def packet(self):
        return TensorPacket(
            source_id="a", target_id="b",
            tensor=np.array([1.0]), shape=(1,),
        )

    def test_add_and_route(self, router, packet):
        router.add_route("b", "b_next")
        hops = router.route(packet)
        assert hops == ["b_next"]

    def test_broadcast(self, router):
        router.add_route("b", "b")
        router.add_route("c", "c")
        pkt = TensorPacket(
            source_id="a", target_id="broadcast",
            tensor=np.array([1.0]), shape=(1,),
        )
        hops = router.route(pkt)
        assert set(hops) == {"b", "c"}

    def test_enqueue_dequeue(self, router, packet):
        router.enqueue(packet, RoutingPolicy(priority=5))
        result = router.dequeue()
        assert result is not None
        p, policy = result
        assert p.source_id == "a"

    def test_ttl_expiry(self, router, packet):
        """Packets with TTL=0 should be dropped."""
        policy = RoutingPolicy(ttl=0)
        router.enqueue(packet, policy)
        result = router.dequeue()
        assert result is None  # expired
        assert router.expired == 1

    def test_priority_ordering(self, router, packet):
        """Higher-priority packets should dequeue first."""
        p1 = TensorPacket(
            source_id="a", target_id="low",
            tensor=np.array([0.0]), shape=(1,), seq_num=1,
        )
        p2 = TensorPacket(
            source_id="a", target_id="high",
            tensor=np.array([1.0]), shape=(1,), seq_num=2,
        )
        router.enqueue(p1, RoutingPolicy(priority=1))
        router.enqueue(p2, RoutingPolicy(priority=10))
        result = router.dequeue()
        assert result is not None
        assert result[0].seq_num == 2  # high priority first

    def test_reliability_tracking(self, router, packet):
        router.add_route("b", "b")
        router.record_success("b")
        router.record_success("b")
        router.record_failure("b")
        s = router.stats()
        route = s["route_table"][0]
        assert route["reliability"] == pytest.approx(2 / 3, abs=0.01)


# ═══════════════════════════════════════════════════════════════
# SelfImprovingBus Persistence Tests
# ═══════════════════════════════════════════════════════════════

class TestSelfImprovingBusPersistence:
    """Save/load roundtrip for the self-improving bus."""

    def test_save_load_roundtrip(self):
        """State must survive a save → load cycle."""
        from cmtip_learn import SelfImprovingBus

        # Create and train a bus
        bus = SelfImprovingBus(learning_rate=0.01)
        bus.register_model(SyntheticEmbeddingBackend("agent-ops", 384, 1))
        bus.register_model(SyntheticEmbeddingBackend("agent-sec", 768, 2))

        # Do a few exchanges
        for i in range(5):
            bus.exchange("agent-ops", "agent-sec",
                         text=f"test message {i}",
                         concepts={"urgent": 0.9})

        original_stats = bus.stats()

        # Save
        with tempfile.TemporaryDirectory() as tmpdir:
            bus.save(tmpdir)

            # Create a fresh bus and load
            bus2 = SelfImprovingBus()
            bus2.register_model(SyntheticEmbeddingBackend("agent-ops", 384, 1))
            bus2.register_model(SyntheticEmbeddingBackend("agent-sec", 768, 2))

            success = bus2.load(tmpdir)
            assert success, "load() returned False"

            loaded_stats = bus2.stats()

            # Verify key metrics survived
            assert loaded_stats["exchanges"]["total"] == original_stats["exchanges"]["total"]
            assert loaded_stats["learning"]["online_updates"] == original_stats["learning"]["online_updates"]
            assert loaded_stats["learning"]["adapter_pairs"] == original_stats["learning"]["adapter_pairs"]
            assert loaded_stats["concepts"]["total_concepts"] == original_stats["concepts"]["total_concepts"]

    def test_load_nonexistent_path(self):
        """Loading a non-existent path should return False."""
        from cmtip_learn import SelfImprovingBus
        bus = SelfImprovingBus()
        assert bus.load("/tmp/nonexistent-cmtip-checkpoint-xyz") is False

    def test_save_creates_files(self):
        """save() must create the expected checkpoint files."""
        from cmtip_learn import SelfImprovingBus

        bus = SelfImprovingBus()
        bus.register_model(SyntheticEmbeddingBackend("a", 128, 1))
        bus.register_model(SyntheticEmbeddingBackend("b", 256, 2))
        bus.exchange("a", "b", text="persistence test", concepts={"test": 0.5})

        with tempfile.TemporaryDirectory() as tmpdir:
            bus.save(tmpdir)
            assert os.path.isdir(os.path.join(tmpdir, "adapters"))
            assert os.path.isfile(os.path.join(tmpdir, "concept_reinforcement.json"))
            assert os.path.isfile(os.path.join(tmpdir, "routing.json"))
            assert os.path.isfile(os.path.join(tmpdir, "stats.json"))


# ═══════════════════════════════════════════════════════════════
# Compute Helpers Tests
# ═══════════════════════════════════════════════════════════════

class TestComputeHelpers:
    """Entropy and penalty computation."""

    def test_attention_entropy_normalized(self):
        """Entropy should be in [0, 1]."""
        # Uniform distribution over 8 keys → each column gets same attention
        # compute_attention_entropy takes (vectors, temperature) not list of heads
        uniform = np.ones((8, 4)) / 8  # 8 vectors, 4 dims
        ent = compute_attention_entropy(uniform)
        # With uniform attention, entropy per dim should be max
        assert ent.shape == (4,)
        assert np.all(ent >= 0.9)  # near max entropy per dimension

    def test_attention_entropy_peaked(self):
        """One-hot distribution → zero entropy."""
        peaked = np.zeros((1, 4))
        peaked[0, 0] = 1.0
        ent = compute_attention_entropy(peaked)
        assert ent.shape == (4,)
        assert ent[0] < 1e-6  # first dim has one-hot → zero entropy

    def test_penalty_tensor_range(self):
        """Penalty mask values must be in [0, 1]."""
        entropy = np.array([0.0, 0.5, 1.0])
        penalty = create_penalty_tensor(entropy, lambda_penalty=1.0)
        assert np.all((0.0 <= penalty) & (penalty <= 1.0))
