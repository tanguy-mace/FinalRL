// ==============================================================================
// FinalRL — Simulateur Vectorisé C++ OpenMP 100 % Natif RocketSim (Bullet3)
// ==============================================================================
// Architecture type GigaLearnCPP :
//   - Physique 100 % bit-exact Rocket League (RocketSim + Bullet3 + collision_meshes)
//   - Parallélisme OpenMP sur tous les threads CPU, zéro GIL Python, zéro sim-to-real gap
//   - Observation canonique 109D (balle + spin, voiture, cages, adversaire, action prec, 34 pads)
//   - Récompenses Zero-Sum + Dense anti-reward-hacking (But ±12, Démo ±1.5, VelBallToGoal,
//     StrongTouch pondérée hauteur/but, VelPlayerToBall curriculum, Boost concave hors kickoff)
//   - State Setters riches : 45 % Kickoffs, 35 % RandomState sol/air, 20 % Attaque/Défense
// ==============================================================================

#include <RocketSim.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <random>
#include <vector>

using namespace RocketSim;

static constexpr int OBS_DIM = 109;
static constexpr int NUM_ACTIONS = 90;
static constexpr int NUM_PADS = 34;

static constexpr float FIELD_X = 4096.0f;
static constexpr float FIELD_Y = 5120.0f;
static constexpr float INV_P = 1.0f / 4096.0f;
static constexpr float INV_V = 1.0f / 2300.0f;
static constexpr float INV_W = 1.0f / 5.5f;
static constexpr float INV_BW = 1.0f / 6.0f;
static constexpr float INV_G = 1.0f / 6000.0f;

static float g_actions[NUM_ACTIONS * 8];
static bool g_rs_initialized = false;

static inline float clampf(float x, float lo, float hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

static inline Vec inv_vec(const Vec& v, float s) {
  return Vec(v.x * s, v.y * s, v.z);
}

struct FastRng {
  uint64_t s;
  explicit FastRng(uint64_t seed = 1) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
  inline uint32_t next_u32() {
    uint64_t x = s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    s = x;
    return static_cast<uint32_t>((x * 0x2545F4914F6CDD1DULL) >> 32);
  }
  inline float u01() {
    return (next_u32() & 0x00FFFFFFu) * (1.0f / 16777216.0f);
  }
  inline float range(float lo, float hi) {
    return lo + (hi - lo) * u01();
  }
};

struct ArenaSlot {
  Arena* arena = nullptr;
  Car* car[2] = {nullptr, nullptr};
  FastRng rng;

  // Suivi par épisode
  int step_count = 0;
  int no_touch_steps = 0;
  int goal_scored = 0;       // 0=none, 1=blue scored, 2=orange scored
  int demo_events[2] = {0, 0}; // demo infligée dans le step courant
  int demo_victim[2] = {0, 0}; // demo subie dans le step courant
  bool kickoff_active = false;
  float kickoff_time = 0.0f;

  // États précédents pour calculs exacts de delta / impulsion
  Vec prev_ball_vel = {0, 0, 0};
  float prev_boost[2] = {33.333f, 33.333f};
  uint64_t last_hit_tick[2] = {0, 0};
  float touch_cd[2] = {0.0f, 0.0f};
  float prev_action[2][8] = {};
};

struct SimPool {
  int n_arenas = 0;
  int n_threads = 14;
  std::vector<ArenaSlot> slots;
};

static void on_goal_cb(Arena*, Team scoring_team, void* user_info) {
  auto* slot = static_cast<ArenaSlot*>(user_info);
  slot->goal_scored = (scoring_team == Team::BLUE) ? 1 : 2;
}

static void on_bump_cb(Arena*, Car* bumper, Car* victim, bool is_demo, void* user_info) {
  if (!is_demo || !bumper || !victim) return;
  auto* slot = static_cast<ArenaSlot*>(user_info);
  int b_idx = (bumper->team == Team::BLUE) ? 0 : 1;
  int v_idx = (victim->team == Team::BLUE) ? 0 : 1;
  if (b_idx != v_idx) {
    slot->demo_events[b_idx] += 1;
    slot->demo_victim[v_idx] += 1;
  }
}

static RotMat yaw_rotmat(float yaw) {
  float c = std::cos(yaw), s = std::sin(yaw);
  Vec f(c, s, 0.0f);
  Vec u(0.0f, 0.0f, 1.0f);
  // RocketSim left-handed: right = up x forward
  Vec r = u.Cross(f).Normalized();
  return RotMat(f, r, u);
}

static void reset_slot_rich(ArenaSlot& sl) {
  float r = sl.rng.u01();
  // Réinitialise proprement les pads à chaque épisode
  sl.arena->ResetToRandomKickoff(static_cast<int>(sl.rng.next_u32() & 0x7FFFFFFFu));

  if (r < 0.45f) {
    // 45 % : Kickoff officiel Soccar (exactement les 5 spawns Rocket League)
    sl.kickoff_active = true;
    sl.kickoff_time = 0.0f;
  } else if (r < 0.80f) {
    // 35 % : RandomState riche (sol + aériennes + vitesses réalistes)
    sl.kickoff_active = false;
    sl.kickoff_time = 0.0f;

    BallState bs{};
    bool high_ball = (sl.rng.u01() < 0.42f);
    bs.pos = Vec(
        sl.rng.range(-3100.0f, 3100.0f),
        sl.rng.range(-3800.0f, 3800.0f),
        high_ball ? sl.rng.range(260.0f, 1150.0f) : sl.rng.range(95.0f, 240.0f)
    );
    bs.vel = Vec(
        sl.rng.range(-900.0f, 900.0f),
        sl.rng.range(-900.0f, 900.0f),
        high_ball ? sl.rng.range(-250.0f, 450.0f) : sl.rng.range(0.0f, 220.0f)
    );
    bs.angVel = Vec(sl.rng.range(-3.0f, 3.0f), sl.rng.range(-3.0f, 3.0f), sl.rng.range(-3.0f, 3.0f));
    sl.arena->ball->SetState(bs);

    for (int t = 0; t < 2; ++t) {
      CarState cs{};
      float sgn = (t == 0) ? 1.0f : -1.0f;
      // Placement biaisé côté défensif respectif pour des situations réalistes 1v1
      float cx = sl.rng.range(-3200.0f, 3200.0f);
      float cy = (t == 0) ? sl.rng.range(-4400.0f, 1800.0f) : sl.rng.range(-1800.0f, 4400.0f);
      cs.pos = Vec(cx, cy, RLConst::CAR_SPAWN_REST_Z);
      Vec to_b = Vec(bs.pos.x - cx, bs.pos.y - cy, 0.0f);
      float base_yaw = std::atan2(to_b.y, to_b.x) + sl.rng.range(-0.9f, 0.9f);
      cs.rotMat = yaw_rotmat(base_yaw);
      float spd = sl.rng.range(150.0f, 1450.0f);
      cs.vel = cs.rotMat.forward * spd;
      cs.angVel = Vec(0, 0, 0);
      cs.boost = sl.rng.range(20.0f, 100.0f);
      cs.isOnGround = true;
      (void)sgn;
      sl.car[t]->SetState(cs);
    }
  } else {
    // 20 % : Scénario Attaque / Défense devant le but (tir dangereux à arrêter + contre-attaque)
    sl.kickoff_active = false;
    sl.kickoff_time = 0.0f;
    int attacker = (sl.rng.u01() < 0.5f) ? 0 : 1;
    int defender = 1 - attacker;
    float sgn = (attacker == 0) ? 1.0f : -1.0f; // +1 attaque vers +Y, -1 attaque vers -Y

    BallState bs{};
    float bx = sl.rng.range(-1800.0f, 1800.0f);
    float by = sgn * sl.rng.range(600.0f, 2800.0f);
    float bz = (sl.rng.u01() < 0.45f) ? sl.rng.range(220.0f, 750.0f) : sl.rng.range(95.0f, 180.0f);
    bs.pos = Vec(bx, by, bz);
    // Balle qui file vers la cage défendue (y = sgn * 5120)
    Vec target_goal(sl.rng.range(-750.0f, 750.0f), sgn * FIELD_Y, sl.rng.range(120.0f, 520.0f));
    Vec dir = (target_goal - bs.pos).Normalized();
    bs.vel = dir * sl.rng.range(600.0f, 1550.0f);
    bs.angVel = Vec(0, 0, 0);
    sl.arena->ball->SetState(bs);

    // Attaquant derrière la balle
    {
      CarState cs{};
      cs.pos = Vec(clampf(bx + sl.rng.range(-700.0f, 700.0f), -3500.0f, 3500.0f),
                   clampf(by - sgn * sl.rng.range(500.0f, 1500.0f), -4400.0f, 4400.0f),
                   RLConst::CAR_SPAWN_REST_Z);
      float yaw = std::atan2(bs.pos.y - cs.pos.y, bs.pos.x - cs.pos.x);
      cs.rotMat = yaw_rotmat(yaw);
      cs.vel = cs.rotMat.forward * sl.rng.range(500.0f, 1500.0f);
      cs.boost = sl.rng.range(35.0f, 100.0f);
      cs.isOnGround = true;
      sl.car[attacker]->SetState(cs);
    }
    // Défenseur devant ou dans sa surface
    {
      CarState cs{};
      cs.pos = Vec(sl.rng.range(-1400.0f, 1400.0f),
                   sgn * sl.rng.range(3400.0f, 4800.0f),
                   RLConst::CAR_SPAWN_REST_Z);
      float yaw = std::atan2(bs.pos.y - cs.pos.y, bs.pos.x - cs.pos.x) + sl.rng.range(-0.6f, 0.6f);
      cs.rotMat = yaw_rotmat(yaw);
      cs.vel = cs.rotMat.forward * sl.rng.range(200.0f, 1100.0f);
      cs.boost = sl.rng.range(30.0f, 100.0f);
      cs.isOnGround = true;
      sl.car[defender]->SetState(cs);
    }
  }

  sl.step_count = 0;
  sl.no_touch_steps = 0;
  sl.goal_scored = 0;
  sl.demo_events[0] = sl.demo_events[1] = 0;
  sl.demo_victim[0] = sl.demo_victim[1] = 0;

  BallState b0 = sl.arena->ball->GetState();
  sl.prev_ball_vel = b0.vel;
  for (int t = 0; t < 2; ++t) {
    CarState c0 = sl.car[t]->GetState();
    sl.prev_boost[t] = c0.boost;
    sl.last_hit_tick[t] = c0.ballHitInfo.isValid ? c0.ballHitInfo.tickCountWhenHit : 0;
    sl.touch_cd[t] = 0.0f;
    std::memset(sl.prev_action[t], 0, sizeof(sl.prev_action[t]));
  }
}

static void write_obs_109(const ArenaSlot& sl, int team, const BallState& bs, const CarState cs[2], float* out) {
  const CarState& me = cs[team];
  const CarState& op = cs[1 - team];
  const float s = (team == 0) ? 1.0f : -1.0f;

  Vec bpos = inv_vec(bs.pos, s);
  Vec bvel = inv_vec(bs.vel, s);
  Vec bang = inv_vec(bs.angVel, s);

  Vec mpos = inv_vec(me.pos, s);
  Vec mvel = inv_vec(me.vel, s);
  Vec mfwd = inv_vec(me.rotMat.forward, s);
  Vec mrgt = inv_vec(me.rotMat.right, s);
  Vec mup  = inv_vec(me.rotMat.up, s);
  Vec mang = inv_vec(me.angVel, s);

  Vec opos = inv_vec(op.pos, s);
  Vec ovel = inv_vec(op.vel, s);
  Vec ofwd = inv_vec(op.rotMat.forward, s);
  Vec oup  = inv_vec(op.rotMat.up, s);

  Vec rb = bpos - mpos;
  Vec rvb = bvel - mvel;
  Vec g_opp = Vec(0.0f, FIELD_Y, 150.0f) - mpos;
  Vec g_own = Vec(0.0f, -FIELD_Y, 150.0f) - mpos;
  Vec ro = opos - mpos;

  int k = 0;
  // 1. Balle (9)
  out[k++] = bpos.x * INV_P; out[k++] = bpos.y * INV_P; out[k++] = bpos.z * INV_P;
  out[k++] = bvel.x * INV_V; out[k++] = bvel.y * INV_V; out[k++] = bvel.z * INV_V;
  out[k++] = bang.x * INV_BW; out[k++] = bang.y * INV_BW; out[k++] = bang.z * INV_BW;

  // 2. Moi global + local balle + statuts (28)
  out[k++] = mpos.x * INV_P; out[k++] = mpos.y * INV_P; out[k++] = mpos.z * INV_P;
  out[k++] = mvel.x * INV_V; out[k++] = mvel.y * INV_V; out[k++] = mvel.z * INV_V;
  out[k++] = mfwd.x; out[k++] = mfwd.y; out[k++] = mfwd.z;
  out[k++] = mup.x;  out[k++] = mup.y;  out[k++] = mup.z;
  out[k++] = mang.x * INV_W; out[k++] = mang.y * INV_W; out[k++] = mang.z * INV_W;

  out[k++] = rb.Dot(mfwd) * INV_P; out[k++] = rb.Dot(mrgt) * INV_P; out[k++] = rb.Dot(mup) * INV_P;
  out[k++] = rvb.Dot(mfwd) * INV_V; out[k++] = rvb.Dot(mrgt) * INV_V; out[k++] = rvb.Dot(mup) * INV_V;
  out[k++] = rb.Length() * INV_P;

  out[k++] = clampf(me.boost * 0.01f, 0.0f, 1.0f);
  out[k++] = me.isOnGround ? 1.0f : 0.0f;
  out[k++] = (!me.hasJumped || me.isOnGround) ? 1.0f : 0.0f;
  out[k++] = me.HasFlipOrJump() ? 1.0f : 0.0f;
  out[k++] = clampf(me.handbrakeVal, 0.0f, 1.0f);
  out[k++] = me.isDemoed ? 1.0f : 0.0f;

  // 3. Cages locales (6)
  out[k++] = g_opp.Dot(mfwd) * INV_P; out[k++] = g_opp.Dot(mrgt) * INV_P; out[k++] = g_opp.Dot(mup) * INV_P;
  out[k++] = g_own.Dot(mfwd) * INV_P; out[k++] = g_own.Dot(mrgt) * INV_P; out[k++] = g_own.Dot(mup) * INV_P;

  // 4. Adversaire (19)
  out[k++] = opos.x * INV_P; out[k++] = opos.y * INV_P; out[k++] = opos.z * INV_P;
  out[k++] = ovel.x * INV_V; out[k++] = ovel.y * INV_V; out[k++] = ovel.z * INV_V;
  out[k++] = ofwd.x; out[k++] = ofwd.y; out[k++] = ofwd.z;
  out[k++] = oup.x;  out[k++] = oup.y;  out[k++] = oup.z;
  out[k++] = ro.Dot(mfwd) * INV_P; out[k++] = ro.Dot(mrgt) * INV_P; out[k++] = ro.Dot(mup) * INV_P;
  out[k++] = clampf(op.boost * 0.01f, 0.0f, 1.0f);
  out[k++] = op.isOnGround ? 1.0f : 0.0f;
  out[k++] = op.HasFlipOrJump() ? 1.0f : 0.0f;
  out[k++] = op.isDemoed ? 1.0f : 0.0f;

  // 5. Action précédente (8)
  for (int j = 0; j < 8; ++j) out[k++] = sl.prev_action[team][j];

  // 6. Distances & vitesse tactiques (5)
  out[k++] = bvel.Length() * INV_V;
  out[k++] = (Vec(0.0f, FIELD_Y, 150.0f) - bpos).Length() * INV_G;
  out[k++] = (Vec(0.0f, -FIELD_Y, 150.0f) - bpos).Length() * INV_G;
  out[k++] = (Vec(0.0f, -FIELD_Y, 150.0f) - mpos).Length() * INV_G;
  out[k++] = (bpos - opos).Length() * INV_P;

  // 7. Tous les 34 pads de boost dans l'ordre symétrique (34)
  const auto& pads = sl.arena->GetBoostPads();
  for (int p = 0; p < NUM_PADS; ++p) {
    int idx = (team == 0) ? p : (NUM_PADS - 1 - p);
    out[k++] = pads[idx]->GetState().isActive ? 1.0f : 0.0f;
  }
  // Total exact : 9 + 28 + 6 + 19 + 8 + 5 + 34 = 109 !
}

extern "C" {

int frl_init(const char* meshes_path, const float* action_table_90x8) {
  std::memcpy(g_actions, action_table_90x8, sizeof(g_actions));
  if (!g_rs_initialized) {
    RocketSim::Init(meshes_path, true);
    g_rs_initialized = true;
  }
  return 0;
}

void* frl_create(int n_arenas, int n_threads, uint32_t seed) {
  auto* pool = new SimPool();
  pool->n_arenas = n_arenas;
  pool->n_threads = std::max(1, n_threads);
  pool->slots.resize(n_arenas);

  omp_set_num_threads(pool->n_threads);
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < n_arenas; ++i) {
    ArenaSlot& sl = pool->slots[i];
    sl.rng = FastRng(static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(i + 1) * 0xBF58476D1CE4E5B9ULL));
    ArenaConfig cfg{};
    cfg.memWeightMode = ArenaMemWeightMode::LIGHT;
    sl.arena = Arena::Create(GameMode::SOCCAR, cfg, 120.0f);
    sl.car[0] = sl.arena->AddCar(Team::BLUE, CAR_CONFIG_OCTANE);
    sl.car[1] = sl.arena->AddCar(Team::ORANGE, CAR_CONFIG_OCTANE);
    sl.arena->SetGoalScoreCallback(on_goal_cb, &sl);
    sl.arena->SetCarBumpCallback(on_bump_cb, &sl);
    reset_slot_rich(sl);
  }
  return static_cast<void*>(pool);
}

void frl_destroy(void* handle) {
  if (!handle) return;
  auto* pool = static_cast<SimPool*>(handle);
  for (auto& sl : pool->slots) {
    delete sl.arena;
    sl.arena = nullptr;
  }
  delete pool;
}

void frl_reset_all(void* handle, float* obs_out) {
  auto* pool = static_cast<SimPool*>(handle);
  omp_set_num_threads(pool->n_threads);
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < pool->n_arenas; ++i) {
    ArenaSlot& sl = pool->slots[i];
    reset_slot_rich(sl);
    BallState bs = sl.arena->ball->GetState();
    CarState cs[2] = {sl.car[0]->GetState(), sl.car[1]->GetState()};
    write_obs_109(sl, 0, bs, cs, obs_out + static_cast<size_t>(2 * i) * OBS_DIM);
    write_obs_109(sl, 1, bs, cs, obs_out + static_cast<size_t>(2 * i + 1) * OBS_DIM);
  }
}

// stats_out[10] :
//  [0]=goals_blue, [1]=goals_org, [2]=touches, [3]=shot_spd_x10_sum,
//  [4]=air_touches, [5]=demos, [6]=kickoff_touches, [7]=kickoff_ms_sum,
//  [8]=episodes_done, [9]=pads_picked
void frl_step(
    void* handle,
    const int32_t* actions,
    int tick_skip,
    int max_ep_steps,
    int no_touch_max,
    float shaping_scale,
    float* obs_out,
    float* rew_out,
    uint8_t* done_out,
    int32_t* stats_out
) {
  auto* pool = static_cast<SimPool*>(handle);
  const float dt_step = static_cast<float>(tick_skip) / 120.0f;

  int32_t g_blue = 0, g_org = 0, g_touches = 0, g_shot_x10 = 0;
  int32_t g_air_t = 0, g_demos = 0, g_kick_cnt = 0, g_kick_ms = 0;
  int32_t g_done = 0, g_pads = 0;

  omp_set_num_threads(pool->n_threads);
  #pragma omp parallel for schedule(static) \
      reduction(+:g_blue,g_org,g_touches,g_shot_x10,g_air_t,g_demos,g_kick_cnt,g_kick_ms,g_done,g_pads)
  for (int i = 0; i < pool->n_arenas; ++i) {
    ArenaSlot& sl = pool->slots[i];

    // Applique les contrôles discrets (90 actions)
    for (int t = 0; t < 2; ++t) {
      int a_id = actions[2 * i + t];
      if (a_id < 0 || a_id >= NUM_ACTIONS) a_id = 0;
      const float* a = &g_actions[a_id * 8];
      CarControls& ctrl = sl.car[t]->controls;
      ctrl.throttle  = a[0];
      ctrl.steer     = a[1];
      ctrl.pitch     = a[2];
      ctrl.yaw       = a[3];
      ctrl.roll      = a[4];
      ctrl.jump      = (a[5] > 0.5f);
      ctrl.boost     = (a[6] > 0.5f);
      ctrl.handbrake = (a[7] > 0.5f);
      std::memcpy(sl.prev_action[t], a, 8 * sizeof(float));
    }

    sl.goal_scored = 0;
    sl.demo_events[0] = sl.demo_events[1] = 0;
    sl.demo_victim[0] = sl.demo_victim[1] = 0;

    // Avance la vraie physique Bullet3 RocketSim
    sl.arena->Step(tick_skip);

    BallState bs = sl.arena->ball->GetState();
    CarState cs[2] = {sl.car[0]->GetState(), sl.car[1]->GetState()};

    float r[2] = {0.0f, 0.0f};
    bool any_touch = false;

    // 1. Détection exacte de touche Bullet3 + StrongTouch + Aérienne + Kickoff
    Vec dv_ball = bs.vel - sl.prev_ball_vel;
    float dv_mag = dv_ball.Length();
    bool touched_team[2] = {false, false};
    for (int t = 0; t < 2; ++t) {
      if (sl.touch_cd[t] > 0.0f) sl.touch_cd[t] = std::max(0.0f, sl.touch_cd[t] - dt_step);
      if (cs[t].ballHitInfo.isValid && cs[t].ballHitInfo.tickCountWhenHit > sl.last_hit_tick[t]) {
        sl.last_hit_tick[t] = cs[t].ballHitInfo.tickCountWhenHit;
        touched_team[t] = true;
        any_touch = true;
      }
    }

    if (sl.kickoff_active) {
      sl.kickoff_time += dt_step;
      if (any_touch) {
        g_kick_cnt += 1;
        g_kick_ms += static_cast<int>(sl.kickoff_time * 1000.0f);
        // Bonus de rapidité au 1er contact kickoff
        float q = clampf((4.2f - sl.kickoff_time) / 2.2f, 0.0f, 1.0f);
        for (int t = 0; t < 2; ++t) {
          if (touched_team[t]) r[t] += 0.85f * q;
        }
        sl.kickoff_active = false;
      } else if (sl.kickoff_time >= 4.5f) {
        sl.kickoff_active = false;
      } else {
        // Légère pression temporelle pendant le kickoff pour des départs tranchants
        float kpen = 0.12f * dt_step;
        r[0] -= kpen;
        r[1] -= kpen;
      }
    }

    // StrongTouch (anti-micro-touch, récompense frappes fortes, dégagements et touches aériennes)
    for (int t = 0; t < 2; ++t) {
      if (touched_team[t] && sl.touch_cd[t] <= 0.0f && dv_mag > 120.0f) {
        float sgn = (t == 0) ? 1.0f : -1.0f;
        Vec to_opp_goal = (Vec(0.0f, sgn * FIELD_Y, 200.0f) - bs.pos).Normalized();
        float bspd = bs.vel.Length();
        float align_g = (bspd > 50.0f) ? clampf((bs.vel / bspd).Dot(to_opp_goal), -0.3f, 1.0f) : 0.0f;
        float dir_mult = (bs.vel.y * sgn < -300.0f) ? 0.0f : (0.35f + 0.65f * std::max(0.0f, align_g));
        float height_mult = 1.0f + 0.75f * clampf((bs.pos.z - 160.0f) / 600.0f, 0.0f, 1.0f);
        float power = clampf(dv_mag / 1500.0f, 0.0f, 1.6f);
        r[t] += (0.38f * shaping_scale) * power * dir_mult * height_mult;
        sl.touch_cd[t] = 0.25f;
        g_touches += 1;
        if (!cs[t].isOnGround && cs[t].pos.z > 130.0f && bs.pos.z > 200.0f) {
          g_air_t += 1;
        }
      }
    }

    // 2. VelocityBallToGoal — STRICTEMENT ZERO-SUM (impossible à reward-hacker !)
    // Apprend simultanément à attaquer/tirer fort ET à défendre/bloquer les tirs adverses !
    {
      Vec to_org = (Vec(0.0f, FIELD_Y, 150.0f) - bs.pos).Normalized();
      Vec to_blu = (Vec(0.0f, -FIELD_Y, 150.0f) - bs.pos).Normalized();
      float v_to_org = bs.vel.Dot(to_org) / 2300.0f;
      float v_to_blu = bs.vel.Dot(to_blu) / 2300.0f;
      // Composante nette zero-sum : positif pour Bleu quand la balle file vers Orange, négatif sinon
      float net_ball_goal = 0.5f * (v_to_org - v_to_blu);
      float r_vbg = 0.065f * net_ball_goal;
      r[0] += r_vbg;
      r[1] -= r_vbg;
    }

    // 3. VelocityPlayerToBall (légère, décroît avec shaping_scale) + Alignement défensif + Boost concave
    for (int t = 0; t < 2; ++t) {
      if (cs[t].isDemoed) continue;
      Vec to_b = bs.pos - cs[t].pos;
      float dist = to_b.Length();
      if (dist > 1e-3f) {
        Vec dir_b = to_b / dist;
        float v_to_b = cs[t].vel.Dot(dir_b) / 2300.0f;
        float w_vpb = sl.kickoff_active ? 0.032f : (0.014f * shaping_scale);
        r[t] += w_vpb * clampf(v_to_b, -0.25f, 1.0f);
      }

      // Prise de boost concave (désactivée pendant le kickoff pour ne jamais fuir le kickoff)
      float b_now = cs[t].boost;
      float b_old = sl.prev_boost[t];
      if (b_now > b_old + 1.0f) {
        g_pads += 1;
        if (!sl.kickoff_active) {
          float d_sqrt = std::sqrt(clampf(b_now, 0.0f, 100.0f) * 0.01f)
                       - std::sqrt(clampf(b_old, 0.0f, 100.0f) * 0.01f);
          r[t] += 0.28f * d_sqrt;
        }
      }
      sl.prev_boost[t] = b_now;
    }

    // 4. Démos (Zero-Sum)
    for (int t = 0; t < 2; ++t) {
      if (sl.demo_events[t] > 0) {
        r[t] += 1.5f * sl.demo_events[t];
        g_demos += sl.demo_events[t];
      }
      if (sl.demo_victim[t] > 0) {
        r[t] -= 1.5f * sl.demo_victim[t];
      }
    }

    // 5. Buts (ANCRE DOMINANTE ABSOLUE Zero-Sum ±12 + bonus vitesse tir +2)
    sl.step_count += 1;
    if (any_touch) sl.no_touch_steps = 0;
    else sl.no_touch_steps += 1;

    uint8_t done = 0;
    if (sl.goal_scored == 1) {
      float bspd = bs.vel.Length();
      float spd_bonus = 2.0f * clampf(bspd / 2500.0f, 0.0f, 1.0f);
      r[0] += 12.0f + spd_bonus;
      r[1] -= 12.0f;
      done = 1;
      g_blue += 1;
      g_shot_x10 += static_cast<int32_t>(bspd * 0.36f);
    } else if (sl.goal_scored == 2) {
      float bspd = bs.vel.Length();
      float spd_bonus = 2.0f * clampf(bspd / 2500.0f, 0.0f, 1.0f);
      r[0] -= 12.0f;
      r[1] += 12.0f + spd_bonus;
      done = 1;
      g_org += 1;
      g_shot_x10 += static_cast<int32_t>(bspd * 0.36f);
    } else if (sl.step_count >= max_ep_steps || sl.no_touch_steps >= no_touch_max) {
      done = 1;
    }

    sl.prev_ball_vel = bs.vel;
    rew_out[2 * i] = r[0];
    rew_out[2 * i + 1] = r[1];
    done_out[2 * i] = done;
    done_out[2 * i + 1] = done;

    if (done) {
      g_done += 1;
      reset_slot_rich(sl);
      bs = sl.arena->ball->GetState();
      cs[0] = sl.car[0]->GetState();
      cs[1] = sl.car[1]->GetState();
    }

    write_obs_109(sl, 0, bs, cs, obs_out + static_cast<size_t>(2 * i) * OBS_DIM);
    write_obs_109(sl, 1, bs, cs, obs_out + static_cast<size_t>(2 * i + 1) * OBS_DIM);
  }

  if (stats_out) {
    stats_out[0] = g_blue;
    stats_out[1] = g_org;
    stats_out[2] = g_touches;
    stats_out[3] = g_shot_x10;
    stats_out[4] = g_air_t;
    stats_out[5] = g_demos;
    stats_out[6] = g_kick_cnt;
    stats_out[7] = g_kick_ms;
    stats_out[8] = g_done;
    stats_out[9] = g_pads;
  }
}

} // extern "C"
