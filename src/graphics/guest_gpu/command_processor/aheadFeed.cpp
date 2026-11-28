#include "graphics/guest_gpu/command_processor/aheadFeed.h"

#include <algorithm>
#include <cstring>

namespace Libs::Graphics {

uint64_t AheadPacketHash(const uint32_t* packet, uint32_t dwords) {
	uint64_t hash = 0xcbf29ce484222325ull;
	for (uint32_t i = 0; i < dwords; i++) {
		hash ^= packet[i];
		hash *= 0x100000001b3ull;
		hash ^= hash >> 29u;
	}
	return hash;
}

namespace {

bool SameSgprs(const HW::UserSgprInfo& a, const HW::UserSgprInfo& b, uint32_t count) {
	return std::memcmp(a.value, b.value, std::min<uint32_t>(count, HW::UserSgprInfo::SGPRS_MAX) * 4u) == 0;
}

bool SameCs(const HW::CsStageRegisters& a, const HW::CsStageRegisters& b) {
	return a.num_thread_x == b.num_thread_x && a.num_thread_y == b.num_thread_y &&
	       a.num_thread_z == b.num_thread_z && a.user_sgpr == b.user_sgpr && a.lds_size == b.lds_size &&
	       a.vgprs == b.vgprs && a.tgid_x_en == b.tgid_x_en && a.tgid_y_en == b.tgid_y_en &&
	       a.tgid_z_en == b.tgid_z_en && a.tg_size_en == b.tg_size_en &&
	       a.tidig_comp_cnt == b.tidig_comp_cnt && a.scratch_en == b.scratch_en;
}

} // namespace

uint32_t AheadCompare(const AheadOp& op, const HW::Context& ctx, const HW::Shader& sh,
                      uint64_t packet_hash) {
	uint32_t diff = AheadDiffNone;
	if (op.packet_hash != packet_hash) diff |= AheadDiffPacket;
	if (op.regs == nullptr) return diff | AheadDiffShaderAddr;
	const auto& r = *op.regs;
	if (op.IsDispatch()) {
		const auto& a = r.sh.GetCs();
		const auto& b = sh.GetCs();
		if (a.cs_regs.data_addr != b.cs_regs.data_addr) diff |= AheadDiffShaderAddr;
		if (!SameCs(a.cs_regs, b.cs_regs)) diff |= AheadDiffCsRegs;
		if (!SameSgprs(a.cs_user_sgpr, b.cs_user_sgpr, 16)) diff |= AheadDiffUserData;
		return diff;
	}
	const auto& av = r.sh.GetVs();
	const auto& bv = sh.GetVs();
	const auto& ap = r.sh.GetPs();
	const auto& bp = sh.GetPs();
	if (av.gs_regs.data_addr != bv.gs_regs.data_addr || av.hs_regs.data_addr != bv.hs_regs.data_addr ||
	    av.es_regs.data_addr != bv.es_regs.data_addr || av.ls_regs.data_addr != bv.ls_regs.data_addr ||
	    ap.ps_regs.data_addr != bp.ps_regs.data_addr) {
		diff |= AheadDiffShaderAddr;
	}
	if (av.gs_regs.user_data_addr != bv.gs_regs.user_data_addr ||
	    av.hs_regs.user_data_addr != bv.hs_regs.user_data_addr ||
	    !SameSgprs(av.gs_user_sgpr, bv.gs_user_sgpr, 32) ||
	    !SameSgprs(av.hs_user_sgpr, bv.hs_user_sgpr, 32) ||
	    !SameSgprs(ap.ps_user_sgpr, bp.ps_user_sgpr, 32)) {
		diff |= AheadDiffUserData;
	}
	if (r.ctx.GetShaderStages() != ctx.GetShaderStages() ||
	    r.ctx.GetRenderTargetMask() != ctx.GetRenderTargetMask()) {
		diff |= AheadDiffStages;
	}
	return diff;
}

bool AheadFeed::Push(AheadOp&& op, std::chrono::milliseconds wait) {
	std::unique_lock lock(m_mutex);
	auto&            queue = m_queues[op.queue % QueueCount];
	if (queue.ops.size() >= m_capacity) {
		m_space.wait_for(lock, wait, [&] { return m_stopped || queue.ops.size() < m_capacity; });
		if (m_stopped || queue.ops.size() >= m_capacity) {
			m_stats.dropped++;
			return false;
		}
	}
	op.seq                = queue.next_seq++;
	queue.last_submission = op.submission_id;
	queue.last_ordinal    = op.ordinal;
	queue.ops.push_back(std::move(op));
	m_stats.pushed++;
	m_stats.max_depth = std::max<uint64_t>(m_stats.max_depth, queue.ops.size());
	lock.unlock();
	m_newer.notify_all();
	return true;
}

void AheadFeed::Clear(uint32_t queue_id) {
	std::scoped_lock lock(m_mutex);
	auto&            queue = m_queues[queue_id % QueueCount];
	m_stats.cleared += queue.ops.size();
	if (!queue.ops.empty()) queue.retired_seq = queue.ops.back().seq;
	queue.ops.clear();
	m_space.notify_all();
}

size_t AheadFeed::Read(uint32_t queue_id, uint64_t after_seq, std::span<AheadOp> out) const {
	std::scoped_lock lock(m_mutex);
	const auto&      queue = m_queues[queue_id % QueueCount];
	if (queue.ops.empty() || out.empty()) return 0;
	// Gapless seqs: index directly.
	const uint64_t first = queue.ops.front().seq;
	size_t         index = after_seq < first ? 0 : static_cast<size_t>(after_seq - first + 1);
	size_t         count = 0;
	for (; index < queue.ops.size() && count < out.size(); index++) out[count++] = queue.ops[index];
	return count;
}

bool AheadFeed::WaitNewer(uint32_t queue_id, uint64_t after_seq,
                          std::chrono::milliseconds timeout) const {
	std::unique_lock lock(m_mutex);
	const auto&      queue = m_queues[queue_id % QueueCount];
	return m_newer.wait_for(lock, timeout,
	                        [&] { return m_stopped || queue.next_seq - 1 > after_seq; }) &&
	       !m_stopped;
}

uint64_t AheadFeed::ProducedSeq(uint32_t queue_id) const {
	std::scoped_lock lock(m_mutex);
	return m_queues[queue_id % QueueCount].next_seq - 1;
}

uint64_t AheadFeed::RetiredSeq(uint32_t queue_id) const {
	std::scoped_lock lock(m_mutex);
	return m_queues[queue_id % QueueCount].retired_seq;
}

AheadFeed::Lookup AheadFeed::Take(uint32_t queue_id, uint64_t submission_id, uint32_t ordinal) {
	Lookup           result;
	bool             retired = false;
	{
		std::scoped_lock lock(m_mutex);
		auto&            queue = m_queues[queue_id % QueueCount];
		const auto       before = [&](const AheadOp& op) {
            return op.submission_id < submission_id ||
                   (op.submission_id == submission_id && op.ordinal < ordinal);
		};
		while (!queue.ops.empty() && before(queue.ops.front())) {
			queue.retired_seq = queue.ops.front().seq;
			queue.ops.pop_front();
			m_stats.retired++;
			retired = true;
		}
		if (!queue.ops.empty() && queue.ops.front().submission_id == submission_id &&
		    queue.ops.front().ordinal == ordinal) {
			result.found = true;
			result.op    = std::move(queue.ops.front());
			queue.retired_seq = result.op.seq;
			queue.ops.pop_front();
			m_stats.retired++;
			retired      = true;
			result.ahead = queue.ops.size();
		} else {
			result.behind = queue.ops.empty() &&
			                (queue.last_submission < submission_id ||
			                 (queue.last_submission == submission_id && queue.last_ordinal < ordinal) ||
			                 queue.next_seq == 1);
		}
	}
	if (retired) m_space.notify_all();
	return result;
}

AheadFeed::Stats AheadFeed::GetStats() const {
	std::scoped_lock lock(m_mutex);
	return m_stats;
}

void AheadFeed::Stop() {
	{
		std::scoped_lock lock(m_mutex);
		m_stopped = true;
	}
	m_space.notify_all();
	m_newer.notify_all();
}

} // namespace Libs::Graphics
