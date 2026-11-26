/**
 * @file osim.hpp
 * @brief Umbrella public header for the OLED Physics & Device Simulator
 *        (liboledsim.a, namespace sim)
 */
#pragma once

// Core utilities
#include "utils/check.hpp"     // IWYU pragma: export
#include "utils/log.hpp"       // IWYU pragma: export
#include "utils/mathutils.hpp" // IWYU pragma: export

// Base types, physical constants, constitutive models, MFEM-style memory
// state machine, and unified task scheduler
#include "base/constants.hpp"    // IWYU pragma: export
#include "base/constitutive.hpp" // IWYU pragma: export
#include "base/memory.hpp"       // IWYU pragma: export
#include "base/scheduler.hpp"    // IWYU pragma: export
#include "base/types.hpp"        // IWYU pragma: export

// 1D heterojunction TCAD mesh
#include "mesh/mesh1d.hpp" // IWYU pragma: export

// MFEM / libCEED-inspired linear algebra library & direct/iterative solvers
#include "linalg/blocktridiagonal.hpp" // IWYU pragma: export
#include "linalg/operator.hpp"         // IWYU pragma: export
#include "linalg/solvers.hpp"          // IWYU pragma: export
#include "linalg/vector.hpp"           // IWYU pragma: export

// Discretization & FVM Jacobian assembly
#include "asm/ddassembler.hpp"      // IWYU pragma: export
#include "fem/sgdiscretization.hpp" // IWYU pragma: export

// Multiphysics OLED solvers & literature parameter inversion
#include "solver/driftdiffusion.hpp"     // IWYU pragma: export
#include "solver/excitonkinetics.hpp"    // IWYU pragma: export
#include "solver/opticaltmm.hpp"         // IWYU pragma: export
#include "solver/parameterinversion.hpp" // IWYU pragma: export
#include "solver/simulator.hpp"          // IWYU pragma: export

// Prior library, stack parser, NERRE literature provider & JSON serialization
#include "io/datainterface.hpp"  // IWYU pragma: export
#include "io/dataprovider.hpp"   // IWYU pragma: export
#include "io/jsonprovider.hpp"   // IWYU pragma: export
#include "io/jsonserializer.hpp" // IWYU pragma: export
#include "io/materialdb.hpp"     // IWYU pragma: export
#include "io/stackparser.hpp"    // IWYU pragma: export
