// SPDX-License-Identifier: Apache-2.0
// Headless two-rod study driver. Geometry and forces arrive from the Python fixture.
#include "PxPhysicsAPI.h"
#include <charconv>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

using namespace physx;

struct ErrorToStderr : PxErrorCallback {
    void reportError(PxErrorCode::Enum code, const char* message, const char*, int) override {
        std::cerr << "PhysX " << int(code) << ": " << message << '\n';
    }
};

static PxVec3 readVec() {
    PxVec3 v;
    std::cin >> v.x >> v.y >> v.z;
    return v;
}

static PxQuat readQuat() {
    PxQuat q;
    std::cin >> q.x >> q.y >> q.z >> q.w;
    return q.getNormalized();
}

int main(int argc, char** argv) {
    const bool replay = argc == 2 && std::string_view(argv[1]) == "--fk";
    const bool gpu = argc == 3 && std::string_view(argv[1]) == "--gpu-tgs";
    unsigned iterations = 0;
    if (gpu) {
        const std::string_view arg(argv[2]);
        const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), iterations);
        if (parsed.ec != std::errc() || parsed.ptr != arg.data() + arg.size() || iterations < 1 || iterations > 255)
            return 1;
    } else if (argc > 1 && !replay) return 1;
    unsigned count, edgeCount;
    float dt;
    if (!(std::cin >> count >> edgeCount >> dt)) return 1;
    const PxVec3 gravity = readVec();
    PxDefaultAllocator allocator;
    ErrorToStderr errors;
    PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors);
    PxTolerancesScale scale;
    PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, scale, false, nullptr);
    if (!physics || !PxInitExtensions(*physics, nullptr)) return 2;
    PxDefaultCpuDispatcher* dispatcher = PxDefaultCpuDispatcherCreate(1);
    PxSceneDesc desc(scale);
    desc.gravity = gravity;
    desc.cpuDispatcher = dispatcher;
    desc.filterShader = PxDefaultSimulationFilterShader;
#ifdef CLOSED_LOOP_PHYSX_GPU
    PxCudaContextManager* cuda = nullptr;
    if (gpu) {
        PxCudaContextManagerDesc context;
        cuda = PxCreateCudaContextManager(*foundation, context);
        if (!cuda || !cuda->contextIsValid()) return 6;
        desc.cudaContextManager = cuda;
        desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
        desc.broadPhaseType = PxBroadPhaseType::eGPU;
        desc.solverType = PxSolverType::eTGS;
    }
#else
    if (gpu) { std::cerr << "Rebuild with CLOSED_LOOP_PHYSX_GPU and CUDA headers.\n"; return 6; }
#endif
    PxScene* scene = physics->createScene(desc);
    if (!scene || (gpu && !(scene->getFlags() & PxSceneFlag::eENABLE_GPU_DYNAMICS))) return 6;
    PxArticulationReducedCoordinate* tree = physics->createArticulationReducedCoordinate();
    tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
    if (gpu) tree->setSolverIterationCounts(iterations, 1);
    tree->setSleepThreshold(0.0f);
    std::vector<PxArticulationLink*> links{tree->createLink(nullptr, PxTransform(PxIdentity))};
    std::vector<PxTransform> rest{PxTransform(PxIdentity)};
    std::vector<unsigned> hinges, parents{0};
    const auto twist = PxArticulationAxis::eTWIST;
    for (unsigned id = 1; id <= count; ++id) {
        unsigned parent, ball;
        float mass, lower, upper;
        std::cin >> parent >> ball >> mass >> lower >> upper;
        if (parent >= id) return 3;
        const PxVec3 pos = readVec();
        const PxQuat rot = readQuat();
        const PxVec3 com = readVec();
        const PxQuat principal = readQuat();
        const PxVec3 inertia = readVec();
        const PxVec3 pivot = readVec();
        const PxVec3 axis = readVec();
        const PxTransform local(pos, rot);
        rest.push_back(rest[parent] * local);
        auto* link = tree->createLink(links[parent], rest.back());
        link->setCMassLocalPose(PxTransform(com, principal));
        link->setMass(mass);
        link->setMassSpaceInertiaTensor(inertia);
        link->setLinearDamping(0.0f);
        link->setAngularDamping(0.0f);
        auto* joint = link->getInboundJoint();
        const PxQuat align = ball ? PxQuat(PxIdentity) : PxShortestRotation(PxVec3(1,0,0), axis);
        const PxTransform childFrame(pivot, align);
        joint->setParentPose(local * childFrame);
        joint->setChildPose(childFrame);
        // Match the frictionless fixture; the legacy SDK joint friction defaults to 0.05.
        joint->setFrictionCoefficient(0.0f);
        for (auto a : {twist, PxArticulationAxis::eSWING1, PxArticulationAxis::eSWING2})
            joint->setFrictionParams(a, PxJointFrictionParams(0, 0, 0));
        if (ball) {
            joint->setJointType(PxArticulationJointType::eSPHERICAL);
            for (auto a : {twist, PxArticulationAxis::eSWING1, PxArticulationAxis::eSWING2})
                joint->setMotion(a, PxArticulationMotion::eFREE);
        } else {
            joint->setJointType(PxArticulationJointType::eREVOLUTE);
            joint->setMotion(twist, PxArticulationMotion::eLIMITED);
            joint->setLimitParams(twist, PxArticulationLimit(lower, upper));
            hinges.push_back(id);
        }
        links.push_back(link);
        parents.push_back(parent);
    }
    scene->addArticulation(*tree);
    std::vector<PxSphericalJoint*> loops;
    for (unsigned i=0; i<edgeCount; ++i) {
        unsigned a,b;
        std::cin >> a >> b;
        const PxVec3 anchorA = readVec();
        const PxVec3 anchorB = readVec();
        auto* joint = PxSphericalJointCreate(*physics,links.at(a),PxTransform(anchorA),links.at(b),PxTransform(anchorB));
        if (!joint) return 4;
        loops.push_back(joint);
    }
    PxU32 posIterations, velIterations;
    tree->getSolverIterationCounts(posIterations, velIterations);
    std::cout << PX_PHYSICS_VERSION_MAJOR << '.' << PX_PHYSICS_VERSION_MINOR << '.' << PX_PHYSICS_VERSION_BUGFIX
              << ' ' << (desc.solverType == PxSolverType::eTGS ? "TGS" : "PGS") << ' '
              << posIterations << ' ' << velIterations << (replay ? " FK" : "") << (gpu ? " GPU" : "") << '\n' << std::setprecision(10);
    for (;;) {
        for (auto id : hinges) {
            auto* joint = links[id]->getInboundJoint();
            std::cout << joint->getJointPosition(twist) << ' ' << joint->getJointVelocity(twist) << ' ';
        }
        for (auto* link : links) {
            const auto pose = link->getGlobalPose();
            std::cout << pose.p.x << ' ' << pose.p.y << ' ' << pose.p.z << ' '
                      << pose.q.x << ' ' << pose.q.y << ' ' << pose.q.z << ' ' << pose.q.w << ' ';
        }
        std::cout << std::endl;
        if (replay) {
            for (auto id : hinges) {
                float angle;
                if (!(std::cin >> angle)) goto finished;
                links[id]->getInboundJoint()->setJointPosition(twist, angle);
            }
            tree->updateKinematic(PxArticulationKinematicFlag::ePOSITION);
            continue;
        }
        for (auto id : hinges) {
            float torque;
            if (!(std::cin >> torque)) goto finished;
            if (torque == 0) continue;
            auto* link = links[id];
            auto* parent = links[parents[id]];
            const PxTransform frame = parent->getGlobalPose() * link->getInboundJoint()->getParentPose();
            const auto moment = frame.q.rotate(PxVec3(torque,0,0));
            link->addTorque(moment);
            if (parents[id] != 0) parent->addTorque(-moment);
        }
        scene->simulate(dt);
        if (!scene->fetchResults(true)) return 5;
    }
finished:
    for (auto* joint : loops) joint->release();
    tree->release();
    scene->release();
    dispatcher->release();
    PxCloseExtensions();
    physics->release();
#ifdef CLOSED_LOOP_PHYSX_GPU
    if (cuda) cuda->release();
#endif
    foundation->release();
    return 0;
}
