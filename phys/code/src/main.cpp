// ============================================================
// 阶段一：基于 PhysX 3.4 刚体的车辆仿真（自行实现的简化车辆动力学）
//   场景：平地 + 四面围墙 + 立柱；直行加速 -> 左转 -> 制动 -> 撞墙
//   两种运行方式：
//     默认         弹出实时的 OpenGL 窗口，可直接看到车在场地里跑
//     --headless   不开窗口，只把 CSV 打到 stdout（适合重定向、批量跑数据）
//     其它参数：--csv 强制输出 CSV；--seconds N 覆盖仿真时长
//
//   为什么不用 PxVehicle：
//     PhysX 3.4 的 PxVehicle 面向带凸包车轮的成品车，悬挂/射线参数与几何强耦合，
//     纯射线车轮在质心、落位高度上极易起步抖动。阶段一只需验证"场景 + 控制 + 碰撞
//     + 数据链路"，故用等效的简化车辆模型：
//       - 纵向：油门推力 / 制动 / 阻力
//       - 横向：轮胎侧向抓地（按侧滑速度线性阻尼，可饱和）
//       - 转向：自行车模型 + P 控制力矩（可回正，不会无限打转）
//     阶段二（PhysX 5）替换为 FEM/PBD 软体车辆。
//
//   窗口内快捷键：ESC 退出 / 空格 暂停 / R 重开
// ============================================================

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <GL/gl.h>

#include "PxPhysicsAPI.h"

#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <io.h>

#pragma comment(lib, "opengl32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "user32.lib")

using namespace physx;

// ---------------- 全局 ----------------
static PxDefaultAllocator      gAllocator;
static PxDefaultErrorCallback  gErrorCallback;
static PxFoundation*           gFoundation = NULL;
static PxPhysics*              gPhysics    = NULL;
static PxDefaultCpuDispatcher* gDispatcher = NULL;
static PxScene*                gScene      = NULL;
static PxMaterial*             gMaterial   = NULL;   // 地面/墙体：正常摩擦
static PxMaterial*             gBodyMat    = NULL;   // 车体：零摩擦（轮胎力由代码施加）
static PxRigidDynamic*         gChassis    = NULL;

const PxReal DT        = 1.0f / 60.0f;
const PxReal MASS      = 1500.0f;

// 车辆参数
const PxReal MAX_DRIVE_FORCE = 5000.0f;   // N，满油门推力（≈0.34g）
const PxReal MAX_BRAKE_FORCE = 12000.0f;  // N
const PxReal DRAG_COEF       = 4.2f;      // N·s/m（等效空气+滚阻）
const PxReal LAT_STIFF       = 12000.0f;  // N·s/m，侧向抓地
const PxReal MAX_LAT_FORCE   = 11000.0f;  // N，抓地力上限

// 转向：最简自行车模型
//   ω_target = v·tan(δ)/L，用 P 控制力矩逼近，天然带回正
const PxReal WHEELBASE      = 2.60f;
const PxReal MAX_STEER_ANG  = 0.52f;      // ≈30°
const PxReal YAW_KP         = 3000.0f;
const PxReal MAX_YAW_TORQUE = 6000.0f;

// 车辆初始位置（沿 -Z 行驶，前方留出加速跑道）
const PxReal SPAWN_Z = 22.0f;

// 车体尺寸（半长）
const PxReal CAR_HX = 0.85f, CAR_HY = 0.35f, CAR_HZ = 1.90f;

// 场地尺寸
const PxReal FIELD_HALF = 40.0f;
const PxReal WALL_H     = 3.0f;
const PxReal WALL_T     = 0.5f;

// 运行时开关
static PxU32  gSteps       = 20 * 60;   // 总步数（20 s）
static bool   gUseWindow   = true;
static bool   gForceCsv    = false;
static bool   gCsvOut      = false;
static bool   gPaused      = false;
static bool   gRestart     = false;

// ---------------- 场景 ----------------
static void setupScene()
{
    PxSceneDesc sceneDesc(gPhysics->getTolerancesScale());
    sceneDesc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
    gDispatcher = PxDefaultCpuDispatcherCreate(2);
    sceneDesc.cpuDispatcher = gDispatcher;
    sceneDesc.filterShader  = PxDefaultSimulationFilterShader;
    gScene = gPhysics->createScene(sceneDesc);
    if (!gScene) { std::printf("ERROR: createScene\n"); std::exit(1); }

    gMaterial = gPhysics->createMaterial(0.6f, 0.6f, 0.4f);

    // 地面
    PxRigidStatic* ground = PxCreatePlane(*gPhysics,
        PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *gMaterial);
    gScene->addActor(*ground);

    // 四面围墙：墙贴在场边外侧，不得侵入场内
    //   位于 z=±(40+T) 的墙沿 X 铺开；位于 x=±(40+T) 的墙沿 Z 铺开
    const PxReal off = FIELD_HALF + WALL_T;
    PxBoxGeometry gWallAlongX(FIELD_HALF, WALL_H, WALL_T);
    PxBoxGeometry gWallAlongZ(WALL_T, WALL_H, FIELD_HALF);

    gScene->addActor(*PxCreateStatic(*gPhysics,
        PxTransform(PxVec3(0.0f, WALL_H, -off)), gWallAlongX, *gMaterial));
    gScene->addActor(*PxCreateStatic(*gPhysics,
        PxTransform(PxVec3(0.0f, WALL_H,  off)), gWallAlongX, *gMaterial));
    gScene->addActor(*PxCreateStatic(*gPhysics,
        PxTransform(PxVec3(-off, WALL_H, 0.0f)), gWallAlongZ, *gMaterial));
    gScene->addActor(*PxCreateStatic(*gPhysics,
        PxTransform(PxVec3( off, WALL_H, 0.0f)), gWallAlongZ, *gMaterial));

    // 场地左前方的柱子，作为附加碰撞目标
    PxBoxGeometry gPillar(0.8f, 2.0f, 0.8f);
    gScene->addActor(*PxCreateStatic(*gPhysics,
        PxTransform(PxVec3(-16.0f, 2.0f, -10.0f)), gPillar, *gMaterial));
}

// ---------------- 车辆刚体 ----------------
static void createVehicle()
{
    // 车体材质摩擦必须为 0，且合成模式取小值：
    //   1) 用地面 0.6 的摩擦时，静摩擦上限 ≈8830 N，正好抵消油门推力，车"推不动"；
    //   2) 平底贴地的接触点还会提供 ≈1100 N·m 阻力矩，把绕 Y 的转向力矩锁死。
    gBodyMat = gPhysics->createMaterial(0.0f, 0.0f, 0.0f);
    gBodyMat->setFrictionCombineMode(PxCombineMode::eMIN);
    gBodyMat->setRestitutionCombineMode(PxCombineMode::eMIN);

    PxBoxGeometry geo(CAR_HX, CAR_HY, CAR_HZ);
    gChassis = PxCreateDynamic(*gPhysics,
        PxTransform(PxVec3(0.0f, CAR_HY + 0.02f, SPAWN_Z)), geo, *gBodyMat, 1.0f);

    gChassis->setMass(MASS);
    const PxReal dx = 2 * CAR_HX, dy = 2 * CAR_HY, dz = 2 * CAR_HZ;
    gChassis->setMassSpaceInertiaTensor(PxVec3(
        MASS * (dy * dy + dz * dz) / 12.0f,
        MASS * (dx * dx + dz * dz) / 12.0f,
        MASS * (dx * dx + dy * dy) / 12.0f));
    gChassis->setLinearDamping(0.0f);
    gChassis->setAngularDamping(0.5f);
    gChassis->setMaxAngularVelocity(6.0f);
    gChassis->setSleepThreshold(0.0f);
    gChassis->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_CCD, false);

    gScene->addActor(*gChassis);
}

static void destroyWorld()
{
    if (gChassis) { gChassis->release(); gChassis = NULL; }
    if (gScene)   { gScene->release();   gScene   = NULL; }
    if (gBodyMat) { gBodyMat->release(); gBodyMat = NULL; }
    if (gMaterial){ gMaterial->release();gMaterial= NULL; }
    if (gDispatcher) { gDispatcher->release(); gDispatcher = NULL; }
}

static void buildWorld()
{
    setupScene();
    createVehicle();
}

// ---------------- 控制时序 ----------------
struct Phase { PxReal t0, t1, accel, brake, steer; PxU32 name_id; };
static const char* PHASE_NAMES[] = { "settle", "accel", "turn", "brake", "impact" };

static const Phase gPhases[] = {
    {  0.0f,  1.0f, 0.0f, 0.0f,  0.00f, 0 },   // settle 静置落位
    {  1.0f,  4.0f, 1.0f, 0.0f,  0.00f, 1 },   // accel 直行加速
    {  4.0f,  6.0f, 0.4f, 0.0f,  0.25f, 2 },   // turn  温和左转
    {  6.0f,  8.0f, 0.0f, 1.0f,  0.00f, 3 },   // brake 制动
    {  8.0f, 20.0f, 1.0f, 0.0f,  0.00f, 4 }    // impact 再加速直至撞墙
};
const PxU32 NB_PHASES = sizeof(gPhases) / sizeof(gPhases[0]);

static void sampleInput(PxReal t, PxReal& accel, PxReal& brake, PxReal& steer, const char*& name)
{
    accel = brake = steer = 0.0f;
    name = "none";
    for (PxU32 i = 0; i < NB_PHASES; ++i) {
        if (t >= gPhases[i].t0 && t < gPhases[i].t1) {
            accel = gPhases[i].accel;
            brake = gPhases[i].brake;
            steer = gPhases[i].steer;
            name  = PHASE_NAMES[gPhases[i].name_id];
            return;
        }
    }
}

// 每帧施加简化车辆力/力矩
static void applyVehicleForces(PxReal accel, PxReal brake, PxReal steer)
{
    const PxTransform pose = gChassis->getGlobalPose();
    const PxVec3 fwd   = pose.q.rotate(PxVec3(0.0f, 0.0f, -1.0f));  // 车头
    const PxVec3 right = pose.q.rotate(PxVec3(1.0f, 0.0f,  0.0f));  // 车右
    const PxVec3 v     = gChassis->getLinearVelocity();

    const PxReal vFwd = v.dot(fwd);
    const PxReal vLat = v.dot(right);

    // 纵向：油门 - 制动 - 阻力
    PxReal longForce = accel * MAX_DRIVE_FORCE;
    if (brake > 0.0f)
        longForce -= brake * MAX_BRAKE_FORCE * (vFwd > 0.1f ? 1.0f : (vFwd < -0.1f ? -1.0f : 0.0f));
    longForce -= DRAG_COEF * vFwd;
    if (brake > 0.5f && PxAbs(vFwd) < 0.3f) longForce = -vFwd * MASS * 10.0f;  // 抑制停车抖动

    // 横向：轮胎抓地（线性阻尼 + 上限）
    PxReal latForce = PxClamp(-LAT_STIFF * vLat, -MAX_LAT_FORCE, MAX_LAT_FORCE);

    gChassis->addForce(fwd * longForce + right * latForce, PxForceMode::eFORCE);

    // 转向：自行车模型 + P 控制
    //   车头朝 -Z、车右为 +X，绕 +Y 正向旋转 = 车头向 -X（左）偏转，故 ω>0 即左转
    const PxReal omegaYaw = gChassis->getAngularVelocity().y;
    const PxReal delta    = steer * MAX_STEER_ANG;
    PxReal omegaTarget    = 0.0f;
    if (PxAbs(vFwd) > 0.5f) {
        omegaTarget = vFwd * std::tan(delta) / WHEELBASE;
        const PxReal omegaMax = (MAX_LAT_FORCE / MASS) / PxAbs(vFwd);   // 受侧向抓地上限约束
        omegaTarget = PxClamp(omegaTarget, -omegaMax, omegaMax);
    }
    PxReal yawTorque = PxClamp(YAW_KP * (omegaTarget - omegaYaw), -MAX_YAW_TORQUE, MAX_YAW_TORQUE);
    gChassis->addTorque(PxVec3(0.0f, yawTorque, 0.0f), PxForceMode::eFORCE);
}

// ---------------- 单步推进 ----------------
struct StepInfo {
    PxTransform pose;
    PxVec3 v;
    PxReal speed, vFwd, vLat, yawDeg, steer, accel, brake;
    PxU32 impact;
    const char* phase;
    PxReal t;
};

static PxReal gPrevSpeed = 0.0f;
static PxU32  gImpacts   = 0;
static PxReal gMaxSpeed  = 0.0f;
static PxReal gMaxAbsYaw = 0.0f;

static void stepSim(PxU32 step, StepInfo& info)
{
    const PxReal t = step * DT;
    PxReal accel, brake, steer;
    const char* phase;
    sampleInput(t, accel, brake, steer, phase);

    gChassis->wakeUp();
    applyVehicleForces(accel, brake, steer);

    gScene->simulate(DT);
    gScene->fetchResults(true);

    const PxTransform pose = gChassis->getGlobalPose();
    const PxVec3 fwd   = pose.q.rotate(PxVec3(0.0f, 0.0f, -1.0f));
    const PxVec3 right = pose.q.rotate(PxVec3(1.0f, 0.0f,  0.0f));
    const PxVec3 v     = gChassis->getLinearVelocity();
    const PxReal speed = v.magnitude();
    const PxReal vFwd  = v.dot(fwd);
    const PxReal vLat  = v.dot(right);
    const PxReal yawDeg = std::atan2(fwd.x, -fwd.z) * 57.29577951f;

    const PxU32 impact = (speed < gPrevSpeed - 3.0f) ? 1u : 0u;
    if (impact) ++gImpacts;
    if (speed > gMaxSpeed)      gMaxSpeed = speed;
    if (PxAbs(yawDeg) > gMaxAbsYaw) gMaxAbsYaw = PxAbs(yawDeg);
    gPrevSpeed = speed;

    info.pose = pose; info.v = v; info.speed = speed;
    info.vFwd = vFwd; info.vLat = vLat; info.yawDeg = yawDeg;
    info.steer = steer; info.accel = accel; info.brake = brake;
    info.impact = impact; info.phase = phase; info.t = t;
}

static void emitCsv(const StepInfo& s)
{
    std::printf("%.3f,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%.2f,%.2f,%u\n",
                s.t, s.phase, s.pose.p.x, s.pose.p.y, s.pose.p.z,
                s.speed, s.vFwd, s.vLat, s.yawDeg, s.steer, s.accel, s.brake, s.impact);
}

// ============================================================
//                       渲染部分（Win32 + OpenGL 1.1）
// ============================================================
static HDC   gHdc    = NULL;
static HGLRC gHglrc  = NULL;
static HWND  gHwnd   = NULL;
static int   gWinW   = 1280;
static int   gWinH   = 720;

// 程序化资源（不依赖任何图片文件，clone 下来直接能跑）
static GLuint gGridTex   = 0;     // 地面网格纹理
static GLuint gShadowTex = 0;     // 车底软阴影（径向 alpha）
static GLuint gFontBase  = 0;     // HUD 位图字库
static StepInfo gInfo;            // 当前帧状态，供 HUD 使用

// HUD 配色
static const float HUD_TEXT[4] = { 0.94f, 0.96f, 0.98f, 1.0f };
static const float HUD_DIM [4] = { 0.68f, 0.72f, 0.76f, 1.0f };

// ---------------- 程序化纹理 ----------------
static GLuint makeTexture(int w, int h, const unsigned char* rgba)
{
    GLuint id = 0;
    glGenTextures(1, &id);
    glBindTexture(GL_TEXTURE_2D, id);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glBindTexture(GL_TEXTURE_2D, 0);
    return id;
}

// 一格 = 10 m。格线画在贴图四边（四边都画，重复拼接后接缝才连得上）
static void buildGridTexture()
{
    const int N = 128;
    static unsigned char px[N * N * 4];
    for (int y = 0; y < N; ++y) {
        for (int x = 0; x < N; ++x) {
            const int i = (y * N + x) * 4;
            // 基础色：略带冷暖变化的沥青绿灰
            float k = 1.0f + 0.02f * std::sin(x * 0.09f) * std::cos(y * 0.07f);
            px[i + 0] = (unsigned char)(86 * k);
            px[i + 1] = (unsigned char)(94 * k);
            px[i + 2] = (unsigned char)(86 * k);
            px[i + 3] = 255;

            const bool line = (x < 2) || (y < 2) || (x >= N - 2) || (y >= N - 2);
            const bool thin = (x == 2) || (y == 2) || (x == N - 3) || (y == N - 3);
            if (line) {              // 主格线：偏亮的灰白
                px[i + 0] = 158; px[i + 1] = 168; px[i + 2] = 156;
            } else if (thin) {       // 格线外侧一圈浅压痕，看起来更像地砖缝
                px[i + 0] = 104; px[i + 1] = 112; px[i + 2] = 104;
            } else if ((x % 32 == 0) && (y % 32 == 0)) {
                px[i + 0] = 128; px[i + 1] = 138; px[i + 2] = 128;   // 每 2.5 m 一个小点
            }
        }
    }
    gGridTex = makeTexture(N, N, px);
}

// 车底软阴影：黑色 + 径向衰减 alpha
static void buildShadowTexture()
{
    const int N = 64;
    static unsigned char px[N * N * 4];
    const float c = (N - 1) * 0.5f;
    for (int y = 0; y < N; ++y) {
        for (int x = 0; x < N; ++x) {
            const int i = (y * N + x) * 4;
            const float dx = (x - c) / c, dy = (y - c) / c;
            float r = std::sqrt(dx * dx + dy * dy);
            if (r > 1.0f) r = 1.0f;
            const float a = (1.0f - r);
            px[i + 0] = 0; px[i + 1] = 0; px[i + 2] = 0;
            px[i + 3] = (unsigned char)(255.0f * a * a);   // 平方衰减 → 边缘更"软"
        }
    }
    gShadowTex = makeTexture(N, N, px);
    // 阴影是"叠加一层黑影"，不能平铺
    glBindTexture(GL_TEXTURE_2D, gShadowTex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);
    glBindTexture(GL_TEXTURE_2D, 0);
}

// ---------------- 天空渐变 ----------------
static void drawSky()
{
    glDisable(GL_DEPTH_TEST);
    glMatrixMode(GL_PROJECTION);
    glPushMatrix();
    glLoadIdentity();
    glOrtho(0.0, 1.0, 0.0, 1.0, -1.0, 1.0);
    glMatrixMode(GL_MODELVIEW);
    glPushMatrix();
    glLoadIdentity();

    // 三段：天顶深蓝 → 中空 → 地平线泛白
    glBegin(GL_QUAD_STRIP);
    glColor3f(0.26f, 0.44f, 0.76f); glVertex2f(0.0f, 1.00f); glVertex2f(1.0f, 1.00f);
    glColor3f(0.45f, 0.62f, 0.86f); glVertex2f(0.0f, 0.72f); glVertex2f(1.0f, 0.72f);
    glColor3f(0.72f, 0.83f, 0.93f); glVertex2f(0.0f, 0.52f); glVertex2f(1.0f, 0.52f);
    glColor3f(0.87f, 0.91f, 0.93f); glVertex2f(0.0f, 0.40f); glVertex2f(1.0f, 0.40f);
    glEnd();

    glMatrixMode(GL_PROJECTION);
    glPopMatrix();
    glMatrixMode(GL_MODELVIEW);
    glPopMatrix();
    glEnable(GL_DEPTH_TEST);
}

// ---------------- 车底软阴影 ----------------
static void drawVehicleShadow()
{
    const PxTransform pose = gChassis->getGlobalPose();
    const PxVec3 fwd = pose.q.rotate(PxVec3(0.0f, 0.0f, -1.0f));
    const float yawDeg = std::atan2(fwd.x, -fwd.z) * 57.29577951f;

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);                 // 阴影不写深度，避免挡住后续地面/车轮
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, gShadowTex);
    glColor4f(0.0f, 0.0f, 0.0f, 0.74f);

    glPushMatrix();
    glTranslatef(pose.p.x, 0.02f, pose.p.z);   // 抬高 2 cm，防止和地面 z-fighting
    glRotatef(yawDeg, 0.0f, 1.0f, 0.0f);
    const float sx = CAR_HX * 3.0f, sz = CAR_HZ * 2.1f;
    glBegin(GL_QUADS);
    glTexCoord2f(0.0f, 0.0f); glVertex3f(-sx, 0.0f, -sz);
    glTexCoord2f(1.0f, 0.0f); glVertex3f( sx, 0.0f, -sz);
    glTexCoord2f(1.0f, 1.0f); glVertex3f( sx, 0.0f,  sz);
    glTexCoord2f(0.0f, 1.0f); glVertex3f(-sx, 0.0f,  sz);
    glEnd();
    glPopMatrix();

    glDisable(GL_TEXTURE_2D);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
}

// ---------------- HUD ----------------
static void initHudFont()
{
    HFONT font = CreateFontA(-19, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
                             DEFAULT_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS,
                             ANTIALIASED_QUALITY, FF_MODERN, "Consolas");
    if (!font) return;
    HGDIOBJ old = SelectObject(gHdc, font);
    gFontBase = glGenLists(96);
    if (gFontBase) wglUseFontBitmapsA(gHdc, 32, 96, gFontBase);
    SelectObject(gHdc, old);
    DeleteObject(font);
}

static void hudText(float x, float y, const char* s, const float rgba[4])
{
    if (!gFontBase) return;
    glColor4f(rgba[0], rgba[1], rgba[2], rgba[3]);
    glRasterPos2f(x, y);
    glListBase(gFontBase - 32);
    glCallLists((GLsizei)std::strlen(s), GL_UNSIGNED_BYTE, s);
}

static void hudBar(float x, float y, float w, float h, float frac,
                   float r, float g, float b)
{
    if (frac < 0.0f) frac = 0.0f;
    if (frac > 1.0f) frac = 1.0f;

    glColor4f(1.0f, 1.0f, 1.0f, 0.16f);      // 底槽
    glBegin(GL_QUADS);
    glVertex2f(x, y); glVertex2f(x + w, y);
    glVertex2f(x + w, y + h); glVertex2f(x, y + h);
    glEnd();

    glColor4f(r, g, b, 0.95f);               // 填充
    glBegin(GL_QUADS);
    glVertex2f(x, y); glVertex2f(x + w * frac, y);
    glVertex2f(x + w * frac, y + h); glVertex2f(x, y + h);
    glEnd();
}

static void drawHud()
{
    if (!gFontBase) return;

    glMatrixMode(GL_PROJECTION);
    glPushMatrix();
    glLoadIdentity();
    glOrtho(0.0, (double)gWinW, (double)gWinH, 0.0, -1.0, 1.0);   // 左上角为原点
    glMatrixMode(GL_MODELVIEW);
    glPushMatrix();
    glLoadIdentity();

    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    // 半透明底板
    const float PW = 372.0f, PH = 190.0f, PX = 14.0f, PY = 14.0f;
    glColor4f(0.04f, 0.06f, 0.09f, 0.52f);
    glBegin(GL_QUADS);
    glVertex2f(PX, PY); glVertex2f(PX + PW, PY);
    glVertex2f(PX + PW, PY + PH); glVertex2f(PX, PY + PH);
    glEnd();

    // 左侧竖条配色块，弱化"黑框"观感
    glColor4f(0.30f, 0.62f, 0.95f, 0.90f);
    glBegin(GL_QUADS);
    glVertex2f(PX, PY); glVertex2f(PX + 4.0f, PY);
    glVertex2f(PX + 4.0f, PY + PH); glVertex2f(PX, PY + PH);
    glEnd();

    char buf[192];
    float y = PY + 12.0f;
    const float LX = PX + 14.0f;

    std::snprintf(buf, sizeof(buf), "PHYSX 3.4  RIGID-BODY VEHICLE");
    hudText(LX, y, buf, HUD_DIM); y += 26.0f;

    std::snprintf(buf, sizeof(buf), "PHASE  %s%s", gInfo.phase ? gInfo.phase : "-",
                  gPaused ? "   [PAUSED]" : "");
    hudText(LX, y, buf, HUD_TEXT); y += 24.0f;

    std::snprintf(buf, sizeof(buf), "TIME   %6.2f s", gInfo.t);
    hudText(LX, y, buf, HUD_TEXT); y += 24.0f;

    std::snprintf(buf, sizeof(buf), "SPEED  %5.2f m/s  (%5.1f km/h)",
                  gInfo.speed, gInfo.speed * 3.6f);
    hudText(LX, y, buf, HUD_TEXT); y += 24.0f;

    // 转向角：文字 + 左右对称的量条
    const float steerDeg = gInfo.steer * MAX_STEER_ANG * 57.29577951f;
    std::snprintf(buf, sizeof(buf), "STEER  %+6.1f deg", steerDeg);
    hudText(LX, y, buf, HUD_TEXT);
    {
        const float bx = LX + 186.0f, bw = 158.0f, bh = 10.0f;
        const float mid = bx + bw * 0.5f;
        glColor4f(1.0f, 1.0f, 1.0f, 0.16f);
        glBegin(GL_QUADS);
        glVertex2f(bx, y + 4.0f); glVertex2f(bx + bw, y + 4.0f);
        glVertex2f(bx + bw, y + 4.0f + bh); glVertex2f(bx, y + 4.0f + bh);
        glEnd();
        // 中缝
        glColor4f(0.85f, 0.88f, 0.92f, 0.55f);
        glBegin(GL_LINES);
        glVertex2f(mid, y + 3.0f); glVertex2f(mid, y + 5.0f + bh);
        glEnd();
        // 指针：右打正、左打负
        const float f = gInfo.steer;            // -1..1
        const float hw = bw * 0.5f * (f > 0 ? f : -f);
        glColor4f(0.35f, 0.72f, 1.0f, 0.95f);
        glBegin(GL_QUADS);
        if (f >= 0) { glVertex2f(mid, y + 4.0f); glVertex2f(mid + hw, y + 4.0f);
                      glVertex2f(mid + hw, y + 4.0f + bh); glVertex2f(mid, y + 4.0f + bh); }
        else        { glVertex2f(mid - hw, y + 4.0f); glVertex2f(mid, y + 4.0f);
                      glVertex2f(mid, y + 4.0f + bh); glVertex2f(mid - hw, y + 4.0f + bh); }
        glEnd();
    }
    y += 24.0f;

    std::snprintf(buf, sizeof(buf), "YAW    %+6.1f deg", gInfo.yawDeg);
    hudText(LX, y, buf, HUD_TEXT); y += 24.0f;

    // 油门 / 制动
    std::snprintf(buf, sizeof(buf), "THROTTLE");
    hudText(LX, y, buf, HUD_DIM);
    hudBar(LX + 96.0f, y + 3.0f, 120.0f, 11.0f, gInfo.accel, 0.32f, 0.78f, 0.42f);
    std::snprintf(buf, sizeof(buf), "BRAKE");
    hudText(LX + 230.0f, y, buf, HUD_DIM);
    hudBar(LX + 296.0f, y + 3.0f, (PX + PW) - (LX + 296.0f) - 14.0f, 11.0f,
           gInfo.brake, 0.92f, 0.34f, 0.32f);
    y += 26.0f;

    hudText(LX, y, "ESC quit    SPACE pause    R restart", HUD_DIM);

    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);

    glMatrixMode(GL_PROJECTION);
    glPopMatrix();
    glMatrixMode(GL_MODELVIEW);
    glPopMatrix();
}

static void drawBoxColored(PxReal hx, PxReal hy, PxReal hz, PxReal r, PxReal g, PxReal b)
{
    // 六个面，顶面略亮、底面略暗，无光照也有一点立体感
    PxReal top[3] = { r * 1.15f, g * 1.15f, b * 1.15f };
    PxReal bot[3] = { r * 0.55f, g * 0.55f, b * 0.55f };
    PxReal side[3] = { r, g, b };
    if (top[0] > 1) top[0] = 1; if (top[1] > 1) top[1] = 1; if (top[2] > 1) top[2] = 1;

    glBegin(GL_QUADS);
    // +Y 顶
    glColor3f(top[0], top[1], top[2]);
    glVertex3f(-hx, hy, -hz); glVertex3f(hx, hy, -hz);
    glVertex3f(hx, hy, hz);   glVertex3f(-hx, hy, hz);
    // -Y 底
    glColor3f(bot[0], bot[1], bot[2]);
    glVertex3f(-hx, -hy, -hz); glVertex3f(-hx, -hy, hz);
    glVertex3f(hx, -hy, hz);   glVertex3f(hx, -hy, -hz);
    // ±Z
    glColor3f(side[0], side[1], side[2]);
    glVertex3f(-hx, -hy, hz); glVertex3f(hx, -hy, hz);
    glVertex3f(hx, hy, hz);   glVertex3f(-hx, hy, hz);
    glColor3f(side[0] * 0.85f, side[1] * 0.85f, side[2] * 0.85f);
    glVertex3f(hx, -hy, -hz); glVertex3f(-hx, -hy, -hz);
    glVertex3f(-hx, hy, -hz); glVertex3f(hx, hy, -hz);
    // ±X
    glColor3f(side[0] * 0.92f, side[1] * 0.92f, side[2] * 0.92f);
    glVertex3f(hx, -hy, hz);  glVertex3f(hx, -hy, -hz);
    glVertex3f(hx, hy, -hz);  glVertex3f(hx, hy, hz);
    glColor3f(side[0] * 0.78f, side[1] * 0.78f, side[2] * 0.78f);
    glVertex3f(-hx, -hy, -hz); glVertex3f(-hx, -hy, hz);
    glVertex3f(-hx, hy, hz);   glVertex3f(-hx, hy, -hz);
    glEnd();
}

static void setupProjection()
{
    glViewport(0, 0, gWinW, gWinH);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();

    const double fovY   = 50.0 * 3.14159265 / 180.0;
    const double aspect = (gWinH > 0) ? (double)gWinW / (double)gWinH : 1.0;
    const double nearZ  = 0.5, farZ = 600.0;
    const double top    = nearZ * std::tan(fovY * 0.5);
    const double right  = top * aspect;
    glFrustum(-right, right, -top, top, nearZ, farZ);
}

// 手动实现 lookAt（不依赖 GLU）
static void applyCamera(const PxVec3& eye, const PxVec3& target, const PxVec3& up)
{
    PxVec3 f = target - eye;  f.normalize();
    PxVec3 s = f.cross(up);   s.normalize();
    PxVec3 u = s.cross(f);

    // OpenGL 列主序：第一列 = (s.x, u.x, -f.x)
    float m[16] = {
        s.x,  u.x, -f.x, 0.0f,
        s.y,  u.y, -f.y, 0.0f,
        s.z,  u.z, -f.z, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glMultMatrixf(m);
    glTranslatef(-eye.x, -eye.y, -eye.z);
}

static void drawGround()
{
    const float H = (float)FIELD_HALF;

    // 远景地面：一张更大的底板，避免看到场地外的"虚空"
    const float FAR_H = 260.0f;
    glColor3f(0.42f, 0.46f, 0.42f);
    glBegin(GL_QUADS);
    glVertex3f(-FAR_H, -0.03f, -FAR_H); glVertex3f(FAR_H, -0.03f, -FAR_H);
    glVertex3f(FAR_H, -0.03f, FAR_H);   glVertex3f(-FAR_H, -0.03f, FAR_H);
    glEnd();

    // 场内地面：贴程序化网格纹理，一格 10 m
    const float rep = (2.0f * H) / 10.0f;
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, gGridTex);
    glColor3f(1.0f, 1.0f, 1.0f);
    glBegin(GL_QUADS);
    glTexCoord2f(0.0f, 0.0f);  glVertex3f(-H, 0.0f, -H);
    glTexCoord2f(rep,  0.0f);  glVertex3f( H, 0.0f, -H);
    glTexCoord2f(rep,  rep);   glVertex3f( H, 0.0f,  H);
    glTexCoord2f(0.0f, rep);   glVertex3f(-H, 0.0f,  H);
    glEnd();
    glDisable(GL_TEXTURE_2D);

    // 场地中心十字线（细线，只做参考）
    glColor3f(0.62f, 0.66f, 0.62f);
    glBegin(GL_LINES);
    glVertex3f(-H, 0.005f, 0.0f); glVertex3f(H, 0.005f, 0.0f);
    glVertex3f(0.0f, 0.005f, -H); glVertex3f(0.0f, 0.005f, H);
    glEnd();
}

static void drawWallsAndObstacles()
{
    const PxReal off = FIELD_HALF + WALL_T;

    // 四面墙（用线框 + 半高实体表现）
    glColor3f(0.78f, 0.75f, 0.68f);
    glPushMatrix(); glTranslatef(0.0f, WALL_H * 0.5f, -off);
    drawBoxColored(FIELD_HALF, WALL_H * 0.5f, WALL_T, 0.78f, 0.75f, 0.68f); glPopMatrix();

    glPushMatrix(); glTranslatef(0.0f, WALL_H * 0.5f, off);
    drawBoxColored(FIELD_HALF, WALL_H * 0.5f, WALL_T, 0.78f, 0.75f, 0.68f); glPopMatrix();

    glPushMatrix(); glTranslatef(-off, WALL_H * 0.5f, 0.0f);
    drawBoxColored(WALL_T, WALL_H * 0.5f, FIELD_HALF, 0.72f, 0.69f, 0.63f); glPopMatrix();

    glPushMatrix(); glTranslatef(off, WALL_H * 0.5f, 0.0f);
    drawBoxColored(WALL_T, WALL_H * 0.5f, FIELD_HALF, 0.72f, 0.69f, 0.63f); glPopMatrix();

    // 立柱
    glPushMatrix(); glTranslatef(-16.0f, 2.0f, -10.0f);
    drawBoxColored(0.8f, 2.0f, 0.8f, 0.62f, 0.50f, 0.36f); glPopMatrix();
}

static void drawVehicle()
{
    const PxTransform pose = gChassis->getGlobalPose();
    const PxMat33 R(pose.q);

    float m[16] = {
        R.column0.x, R.column0.y, R.column0.z, 0.0f,
        R.column1.x, R.column1.y, R.column1.z, 0.0f,
        R.column2.x, R.column2.y, R.column2.z, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };

    glPushMatrix();
    glTranslatef(pose.p.x, pose.p.y, pose.p.z);
    glMultMatrixf(m);

    // 车身
    drawBoxColored(CAR_HX, CAR_HY, CAR_HZ, 0.80f, 0.18f, 0.15f);
    // 车厢（略窄略高）
    glPushMatrix(); glTranslatef(0.0f, CAR_HY + 0.28f, 0.15f);
    drawBoxColored(0.70f, 0.28f, 0.95f, 0.90f, 0.90f, 0.92f); glPopMatrix();
    // 车头标记（白色小块，指示前进方向）
    glPushMatrix(); glTranslatef(0.0f, CAR_HY + 0.03f, -CAR_HZ + 0.18f);
    drawBoxColored(0.30f, 0.05f, 0.18f, 1.0f, 1.0f, 1.0f); glPopMatrix();

    // 四个车轮
    const PxReal wx = CAR_HX, wz = 1.25f;
    const PxReal wheelX[2] = { -wx, wx };
    const PxReal wheelZ[2] = { -wz, wz };
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            glPushMatrix();
            glTranslatef(wheelX[i], -CAR_HY + 0.02f, wheelZ[j]);
            drawBoxColored(0.12f, 0.22f, 0.36f, 0.12f, 0.12f, 0.13f);
            glPopMatrix();
        }
    }
    glPopMatrix();
}

static void render()
{
    glClearColor(0.53f, 0.70f, 0.90f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    // 1) 天空渐变（铺满整屏，不参与深度）
    drawSky();

    // 2) 跟随相机：车后上方
    setupProjection();
    const PxTransform pose = gChassis->getGlobalPose();
    const PxVec3 fwd = pose.q.rotate(PxVec3(0.0f, 0.0f, -1.0f));
    PxVec3 eye    = pose.p - fwd * 11.0f + PxVec3(0.0f, 5.5f, 0.0f);
    PxVec3 target = pose.p + PxVec3(0.0f, 0.8f, 0.0f);
    applyCamera(eye, target, PxVec3(0.0f, 1.0f, 0.0f));

    // 3) 地面 → 阴影 → 墙体/立柱 → 车
    drawGround();
    drawVehicleShadow();
    drawWallsAndObstacles();
    drawVehicle();

    // 4) HUD 覆盖层
    drawHud();

    SwapBuffers(gHdc);
}

// ---------------- 窗口过程 ----------------
static LRESULT CALLBACK wndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
    switch (msg) {
    case WM_SIZE:
        gWinW = LOWORD(lParam);
        gWinH = HIWORD(lParam);
        if (gWinW < 1) gWinW = 1;
        if (gWinH < 1) gWinH = 1;
        setupProjection();
        return 0;
    case WM_KEYDOWN:
        if (wParam == VK_ESCAPE) { PostQuitMessage(0); return 0; }
        if (wParam == VK_SPACE)  { gPaused = !gPaused; return 0; }
        if (wParam == 'R')       { gRestart = true; return 0; }
        return 0;
    case WM_CLOSE:
        PostQuitMessage(0);
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    default:
        break;
    }
    return DefWindowProcA(hwnd, msg, wParam, lParam);
}

static bool createWindowAndGL(HINSTANCE hInst)
{
    WNDCLASSEXA wc;
    std::memset(&wc, 0, sizeof(wc));
    wc.cbSize        = sizeof(WNDCLASSEXA);
    wc.style         = CS_OWNDC;
    wc.lpfnWndProc   = wndProc;
    wc.hInstance     = hInst;
    wc.hCursor       = LoadCursor(NULL, IDC_ARROW);
    wc.lpszClassName = "VehicleSimGL";
    if (!RegisterClassExA(&wc)) return false;

    RECT rc = { 0, 0, gWinW, gWinH };
    AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, FALSE);

    gHwnd = CreateWindowExA(0, "VehicleSimGL", "vehicle_sim | PhysX 3.4 rigid-body vehicle",
                            WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
                            rc.right - rc.left, rc.bottom - rc.top,
                            NULL, NULL, hInst, NULL);
    if (!gHwnd) return false;

    gHdc = GetDC(gHwnd);

    PIXELFORMATDESCRIPTOR pfd;
    std::memset(&pfd, 0, sizeof(pfd));
    pfd.nSize      = sizeof(pfd);
    pfd.nVersion   = 1;
    pfd.dwFlags    = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    pfd.iPixelType = PFD_TYPE_RGBA;
    pfd.cColorBits = 24;
    pfd.cDepthBits = 24;
    pfd.iLayerType = PFD_MAIN_PLANE;

    int fmt = ChoosePixelFormat(gHdc, &pfd);
    if (!fmt) return false;
    if (!SetPixelFormat(gHdc, fmt, &pfd)) return false;

    gHglrc = wglCreateContext(gHdc);
    if (!gHglrc) return false;
    if (!wglMakeCurrent(gHdc, gHglrc)) return false;

    glEnable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);   // 墙体双面可见

    // 程序化资源：地面网格纹理、阴影贴图、HUD 字库
    buildGridTexture();
    buildShadowTexture();
    initHudFont();

    setupProjection();
    ShowWindow(gHwnd, SW_SHOW);
    UpdateWindow(gHwnd);
    return true;
}

static void destroyWindowAndGL()
{
    if (gHglrc) {
        if (gGridTex)   { glDeleteTextures(1, &gGridTex);   gGridTex = 0; }
        if (gShadowTex) { glDeleteTextures(1, &gShadowTex); gShadowTex = 0; }
        if (gFontBase)  { glDeleteLists(gFontBase, 96);      gFontBase = 0; }
        wglMakeCurrent(NULL, NULL); wglDeleteContext(gHglrc); gHglrc = NULL;
    }
    if (gHdc)   { ReleaseDC(gHwnd, gHdc); gHdc = NULL; }
    if (gHwnd)  { DestroyWindow(gHwnd); gHwnd = NULL; }
}

// ============================================================
//                           主函数
// ============================================================
int main(int argc, char** argv)
{
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--headless") == 0) gUseWindow = false;
        else if (std::strcmp(argv[i], "--csv") == 0) gForceCsv = true;
        else if (std::strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) {
            gSteps = (PxU32)(std::atof(argv[++i]) * 60.0);
            if (gSteps < 60) gSteps = 60;
        }
    }

    // stdout 被重定向（> file）或显式要求时输出 CSV
    gCsvOut = gForceCsv || (_isatty(_fileno(stdout)) == 0);

    gFoundation = PxCreateFoundation(PX_FOUNDATION_VERSION, gAllocator, gErrorCallback);
    if (!gFoundation) { std::printf("ERROR: foundation\n"); return 1; }

    gPhysics = PxCreatePhysics(PX_PHYSICS_VERSION, *gFoundation,
                               PxTolerancesScale(), false, NULL);
    if (!gPhysics) { std::printf("ERROR: physics\n"); return 1; }

    PxInitExtensions(*gPhysics, NULL);
    buildWorld();

    if (gCsvOut) {
        std::printf("# PhysX 3.4 rigid-body vehicle sim | dt=%.5f | mass=%.0f\n", DT, MASS);
        std::printf("t,phase,px,py,pz,speed,v_fwd,v_lat,yaw_deg,steer,accel,brake,impact\n");
    }

    StepInfo info;
    std::memset(&info, 0, sizeof(info));

    // ---------------- 无窗口模式：一次跑完，退出 ----------------
    if (!gUseWindow) {
        for (PxU32 step = 0; step < gSteps; ++step) {
            stepSim(step, info);
            if (gCsvOut) emitCsv(info);
        }
        std::fprintf(stderr,
            "[done] pos=(%.2f,%.2f,%.2f) peak_v=%.2f m/s max_yaw=%.1f deg impacts=%u\n",
            gChassis->getGlobalPose().p.x, gChassis->getGlobalPose().p.y,
            gChassis->getGlobalPose().p.z, gMaxSpeed, gMaxAbsYaw, gImpacts);

        destroyWorld();
        PxCloseExtensions();
        gPhysics->release();
        gFoundation->release();
        return 0;
    }

    // ---------------- 窗口模式：实时推进 + 渲染 ----------------
    HINSTANCE hInst = GetModuleHandleA(NULL);
    if (!createWindowAndGL(hInst)) {
        std::fprintf(stderr, "ERROR: 创建窗口/OpenGL 上下文失败，可改用 --headless\n");
        destroyWorld();
        PxCloseExtensions();
        gPhysics->release();
        gFoundation->release();
        return 1;
    }

    PxU32  step    = 0;
    double accum   = 0.0;
    ULONGLONG last = GetTickCount64();

    for (;;) {
        MSG msg;
        while (PeekMessageA(&msg, NULL, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) goto window_done;
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        if (!IsWindowVisible(gHwnd)) break;

        if (gRestart) {
            gRestart = false;
            destroyWorld();
            buildWorld();
            step = 0; accum = 0.0;
            gPrevSpeed = gMaxSpeed = gMaxAbsYaw = 0.0f;
            gImpacts = 0;
            if (gCsvOut) std::printf("# restart\n");
        }

        const ULONGLONG now = GetTickCount64();
        double dtReal = (double)(now - last) / 1000.0;
        last = now;
        if (dtReal > 0.25) dtReal = 0.25;   // 拖动窗口等造成的大跳步，钳一下

        if (!gPaused) {
            accum += dtReal;
            int guard = 0;
            while (accum >= DT && guard < 8) {
                stepSim(step, info);
                if (gCsvOut) emitCsv(info);
                ++step;
                accum -= DT;
                ++guard;
                if (step >= gSteps) {   // 一轮跑完，自动重开，便于持续观察
                    destroyWorld();
                    buildWorld();
                    step = 0;
                    gPrevSpeed = gMaxSpeed = gMaxAbsYaw = 0.0f;
                    gImpacts = 0;
                    if (gCsvOut) std::printf("# next run\n");
                }
            }
        }

        // 标题栏显示实时状态
        if (gChassis) {
            char title[192];
            std::snprintf(title, sizeof(title),
                "vehicle_sim | %s | v=%.2f m/s | yaw=%.1f deg%s",
                info.phase ? info.phase : "-", info.speed, info.yawDeg,
                gPaused ? " | PAUSED" : "");
            SetWindowTextA(gHwnd, title);
        }

        gInfo = info;             // 供 HUD 读取
        render();
        Sleep(1);
    }

window_done:
    destroyWindowAndGL();
    destroyWorld();
    PxCloseExtensions();
    gPhysics->release();
    gFoundation->release();
    return 0;
}
