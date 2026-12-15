// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// An independent, planar, one-cylinder model. SI units, gravity along -Y, hinge axes along Z.
#include "PxPhysicsAPI.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace physx;

static const PxVec3 axle(0, 0, 1);
static const PxVec3 pinA(0.32f, -0.52f, 0);
static constexpr float pinRadius = 1.2f;
static constexpr float theta0 = 20.0f * PxPi / 180;
static constexpr float theta1 = 50.0f * PxPi / 180;

static PxVec3 seat(float angle) {
    return PxQuat(angle, axle).rotate(PxVec3(pinRadius, 0, 0));
}

static PxArticulationLink* addBar(PxArticulationReducedCoordinate& tree, PxArticulationLink& parent,
                                  const PxTransform& frame, bool slide, float mass, float length, float radius, float comX) {
    auto* link = tree.createLink(&parent, parent.getGlobalPose() * frame);
    link->setMass(mass);
    link->setCMassLocalPose(PxTransform(PxVec3(comX, 0, 0)));
    const float transverse = mass * (length * length + 3 * radius * radius) / 12;
    link->setMassSpaceInertiaTensor(PxVec3(0.5f * mass * radius * radius, transverse, transverse));
    link->setLinearDamping(0);
    link->setAngularDamping(0);
    auto* joint = link->getInboundJoint();
    const PxTransform axis(slide ? PxQuat(PxIdentity) : PxQuat(-PxHalfPi, PxVec3(0, 1, 0)));
    joint->setParentPose(frame * axis);
    joint->setChildPose(axis);
    joint->setFrictionCoefficient(0);
    const auto dof = slide ? PxArticulationAxis::eX : PxArticulationAxis::eTWIST;
    joint->setJointType(slide ? PxArticulationJointType::ePRISMATIC : PxArticulationJointType::eREVOLUTE);
    joint->setMotion(dof, slide ? PxArticulationMotion::eLIMITED : PxArticulationMotion::eFREE);
    if (slide) joint->setLimitParams(dof, PxArticulationLimit(-0.10f, 0.40f));
    joint->setFrictionParams(dof, PxJointFrictionParams(0, 0, 0));
    return link;
}

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const int us = std::atoi(argv[1]);
    if (us != 500 && us != 1000 && us != 2500) return 2;
    const float dt = us * 1.0e-6f;
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors);
    PxTolerancesScale scale;
    auto* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, scale);
    if (!physics || !PxInitExtensions(*physics, nullptr)) return 3;
    auto* dispatcher = PxDefaultCpuDispatcherCreate(1);
    PxCudaContextManagerDesc context;
    auto* cuda = PxCreateCudaContextManager(*foundation, context);
    if (!cuda || !cuda->contextIsValid()) return 4;
    PxSceneDesc desc(scale);
    desc.gravity = PxVec3(0, -9.81f, 0);
    desc.cpuDispatcher = dispatcher;
    desc.filterShader = PxDefaultSimulationFilterShader;
    desc.cudaContextManager = cuda;
    desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType = PxBroadPhaseType::eGPU;
    desc.solverType = PxSolverType::eTGS;
    auto* scene = physics->createScene(desc);
    if (!scene || !(scene->getFlags() & PxSceneFlag::eENABLE_GPU_DYNAMICS)) return 5;
    auto* tree = physics->createArticulationReducedCoordinate();
    tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
    tree->setSolverIterationCounts(32, 1);
    tree->setSleepThreshold(0);
    auto* base = tree->createLink(nullptr, PxTransform(PxIdentity));
    const auto offset = seat(theta0) - pinA;
    const float l0 = offset.magnitude(), l1 = (seat(theta1) - pinA).magnitude();
    auto* boom = addBar(*tree, *base, PxTransform(PxQuat(theta0, axle)), false, 180, 2, 0.1f, 1);
    auto* barrel = addBar(*tree, *base, PxTransform(pinA, PxQuat(std::atan2(offset.y, offset.x), axle)),
                          false, 22, 0.93f, 0.065f, 0.465f);
    auto* rod = addBar(*tree, *barrel, PxTransform(PxVec3(l0, 0, 0)), true, 12, 0.86f, 0.04f, -0.43f);
    scene->addArticulation(*tree);
    const PxQuat pinAxis(-PxHalfPi, PxVec3(0, 1, 0));
    auto* eye = PxRevoluteJointCreate(*physics, boom, PxTransform(PxVec3(pinRadius, 0, 0), pinAxis),
                                      rod, PxTransform(pinAxis));
    if (!eye) return 6;
    auto* slide = rod->getInboundJoint();
    std::cerr << PX_PHYSICS_VERSION_MAJOR << '.' << PX_PHYSICS_VERSION_MINOR << '.' << PX_PHYSICS_VERSION_BUGFIX
              << " GPU TGS 32 + 1, step (us) " << us << "\n";
    std::cout << "time_s,target_m,slide_length_m,force_N,seat_x,seat_y,seat_z,eye_x,eye_y,eye_z,tip_x,tip_y,tip_z,axis_sine\n"
              << std::setprecision(10);
    for (int i=0; i<=3000000/us; ++i) {
        double time = i * us * 1.0e-6;
        double omega = 2 * 3.141592653589793 / 2.5;
        double phase = omega * std::max(0., time - 0.5);
        double goal = l0 + 0.5 * (l1 - l0) * (1 - std::cos(phase));
        double rate = 0.5 * (l1 - l0) * omega * std::sin(phase);
        double length = double(l0) + slide->getJointPosition(PxArticulationAxis::eX);
        double speed = slide->getJointVelocity(PxArticulationAxis::eX);
        double force = std::clamp(2500000. * (goal - length) + 40000. * (rate - speed), -30000., 30000.);
        const auto b = boom->getGlobalPose(), r = rod->getGlobalPose();
        const auto pin = b.transform(PxVec3(pinRadius, 0, 0)), tip = b.transform(PxVec3(2, 0, 0));
        const auto angleSin = b.q.rotate(axle).cross(r.q.rotate(axle)).magnitude();
        std::cout << time << ',' << goal << ',' << length << ',' << force;
        for (const auto& v : {pin, r.p, tip}) std::cout << ',' << v.x << ',' << v.y << ',' << v.z;
        std::cout << ',' << angleSin << '\n';
        if (i == 3000000/us) break;
        // Equal and opposite axial efforts. The boom receives no direct drive.
        const PxVec3 f = barrel->getGlobalPose().q.rotate(PxVec3(float(force), 0, 0));
        rod->addForce(f);
        barrel->addForce(-f);
        scene->simulate(dt);
        if (!scene->fetchResults(true)) return 7;
    }
    eye->release();
    tree->release();
    scene->release();
    cuda->release();
    dispatcher->release();
    PxCloseExtensions();
    physics->release();
    foundation->release();
    return 0;
}
