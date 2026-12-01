#include "density_solver.h"
#include <filesystem>
#include <unistd.h>
#include <string>

#ifdef ENABLE_DENSITY_SOLVER_TIMER
#pragma message("Building with ENABLE_DENSITY_SOLVER_TIMER.")
Density_solver_timer::Density_solver_timer() {}
Density_solver_timer::~Density_solver_timer() {}
void Density_solver_timer::reset() {
    this->density_solver.reset();
    this->density_solver_kernel.reset();
    this->chemical_potential.reset();
    this->update_density.reset();
    return;
}
void Density_solver_timer::show(std::ostream& output) const {
    output << std::left << std::setw(20) << "density_solver"             << ": " << this->density_solver.time_cost_millisecond() << " [ms]" << std::endl;
    output << std::left << std::setw(20) << "  density_solver_kernel"    << ": " << this->density_solver_kernel.time_cost_millisecond() << " [ms]" << std::endl;
    output << std::left << std::setw(20) << "  chemical_potential"       << ": " << this->chemical_potential.time_cost_millisecond() << " [ms]" << std::endl;
    output << std::left << std::setw(20) << "  update_density"           << ": " << this->update_density.time_cost_millisecond() << " [ms]" << std::endl;
    return;
}
#endif //ENABLE_DENSITY_SOLVER_TIMER

template<typename T>
Density_solver<T>::Density_solver(const Density_solver_control& density_solver_control,
                                  const Mesh_control& mesh_control,
                                  const Geometry& geometry,
                                  const Spin& spin,
                                  const Stencil<T>& stencil,
                                  const std::vector<Psp8_file>& psp8_files,
                                  const Domain_parallel_vertices_3D& domain_vertices) 
                                : density_solver_control(density_solver_control),
                                  mesh_control(mesh_control),
                                  geometry(geometry),
                                  spin(spin),
                                  stencil(stencil),
                                  psp8_files(psp8_files),
                                  domain_vertices(domain_vertices),
                                  smearing(this->density_solver_control.smearing_control),
                                  domain_band_mpi_package(this->domain_vertices, this->domain_vertices_with_band),
                                  eigen_solver(this->density_solver_control.eigen_solver_control,
                                               this->mesh_control,
                                               this->geometry,
                                               this->stencil,
                                               this->psp8_files,
                                               this->domain_vertices_with_band),
                                  density_matrix_solver(this->density_solver_control.density_matrix_solver_control,
                                                        this->mesh_control,
                                                        this->geometry,
                                                        this->stencil,
                                                        this->domain_vertices_with_band) {}

template<typename T>
Density_solver<T>::~Density_solver() {}

template<typename T>
void Density_solver<T>::generate_initial_electron_density() {
    std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
    std::vector<Atom> image_atoms;
    Atom_method::generate_valid_images(this->geometry.atoms, image_atoms, this->geometry.cell_type,
                                       this->domain_vertices, this->mesh_control.is_periodic,
                                       this->mesh_control.delta_x, this->mesh_control.delta_y, this->mesh_control.delta_z,
                                       this->geometry.a, this->geometry.b, this->geometry.c,
                                       this->psp8_files, 0);
    for (std::vector<Atom>::iterator it = image_atoms.begin(); it != image_atoms.end(); ++it) {
        Vertices_3D atom_vertice =
                            this->domain_vertices.local_vertices.get_overlap_vertices(it->generate_rc_vertices(
                            this->geometry.cell_type, this->mesh_control.delta_x, this->mesh_control.delta_y,
                            this->mesh_control.delta_z, this->psp8_files[it->type].charge_cut_x,
                            this->psp8_files[it->type].charge_cut_y, this->psp8_files[it->type].charge_cut_z));
        if (atom_vertice.get_size() == 0) continue;
        Array_3D<T> atom_initial_electron_density =
                                    it->generate_initial_electron_density_array<T>(this->geometry.cell_type,
                                    atom_vertice.generate_ex_vertices(this->stencil.FDn),
                                    this->psp8_files[it->type], this->mesh_control.delta_x, this->mesh_control.delta_y,
                                    this->mesh_control.delta_z);
        atom_initial_electron_density.accumulate_overlap(this->electron_density_init);
        if (this->psp8_files[it->type].fchrg > 1e-12) {
            Array_3D<T> atom_initial_electron_density_core =
                                    it->generate_initial_electron_density_core_array<T>(this->geometry.cell_type, atom_vertice,
                                    this->psp8_files[it->type], this->mesh_control.delta_x, this->mesh_control.delta_y,
                                    this->mesh_control.delta_z);
            atom_initial_electron_density_core.accumulate_overlap(this->electron_density_core);
        }
        if (this->spin.get_spin_type() == 1) {
            Array_3D<T> atom_initial_magnetization_z = atom_initial_electron_density * (it->atom_spin[2] / this->psp8_files[it->type].zion);
            atom_initial_magnetization_z.accumulate_overlap(this->magnetization_z);
        } else if (this->spin.get_spin_type() > 1) {
            assert(this->spin.get_spin_type() <= 1);
        }
    }
    std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
    if (this->domain_vertices.get_comm_rank() == 0) {
        std::cout << "The generate_initial_electron_density took " << Tools::time_cost(begin, end) << "." << std::endl;
    }
    return;
}

template<typename T>
void Density_solver<T>::cal_magnetization_z() {
    assert(this->spin.get_spin_type() <= 1);
    if (this->spin.get_spin_type() == 1) {
        Linalg::hadamard_minus_general(this->magnetization_z.data,
                                       this->electron_densities[0].data,
                                       this->electron_densities[1].data,
                                       this->magnetization_z.length);
        T total_magz = this->mesh_control.delta_V * Linalg::vector_sum(this->magnetization_z.data,
            this->magnetization_z.length, this->domain_vertices.comm);
        if (this->domain_vertices.get_comm_rank() == 0) {
            std::cout << "total_magz = "
                    << std::fixed << std::setprecision(6) << std::setw(10) << total_magz
                    << std::endl;
        }
    }
    return;
}

template<typename T>
T& Density_solver<T>::generate_electron_charge() {
    std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
    T int_rho = this->electron_density_init.vector_sum();
    MPI_Datatype mpi_datatype = Linalg::get_mpi_datatype<T>();
    MPI_Allreduce(MPI_IN_PLACE, &int_rho, 1, mpi_datatype, MPI_SUM, this->domain_vertices.comm);
    this->electron_charge = int_rho * this->mesh_control.delta_V;
    if (this->domain_vertices.get_comm_rank() == 0) {
        std::cout << "Electron charge of system = " << std::setprecision(13) << this->electron_charge << std::endl;
    }
    std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
    if (this->domain_vertices.get_comm_rank() == 0) {
        std::cout << "The generate_initial_electron_charge took " << Tools::time_cost(begin, end) << "." << std::endl;
    }
    return this->electron_charge;
}

template<typename T>
void Density_solver<T>::solve_eigen_problem(const Array_3D<T>& effective_potentail_loc) {
    Array_3D<T> effective_potentail_loc_reshape(this->domain_vertices_with_band.get_3D_local_vertices());
    this->domain_band_mpi_package.send_data(effective_potentail_loc, effective_potentail_loc_reshape);
    bool print_flag = this->domain_vertices.get_domain_3d_comm_rank() == 0 ? true : false;
    this->eigen_solver.run(effective_potentail_loc_reshape, print_flag);
    return;
}

template<typename T>
void Density_solver<T>::solve_density_matrix(const Array_3D<T>& effective_potentail_loc) {
    std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
    Array_3D<T> effective_potentail_loc_reshape(this->domain_vertices_with_band.get_3D_local_vertices());
    this->domain_band_mpi_package.send_data(effective_potentail_loc, effective_potentail_loc_reshape);
    this->density_matrix_solver.run(effective_potentail_loc_reshape);
    std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
    if (this->domain_vertices.get_comm_rank() == 0) {
        std::cout << "The solve_density_matrix run took " << Tools::time_cost(begin, end) << "." << std::endl;
    }
    return;
}

template<typename T>
T& Density_solver<T>::evaluate_chemical_potential() {
    #ifdef ENABLE_DENSITY_SOLVER_TIMER
        this->density_solver_timer.chemical_potential.start();
    #endif //ENABLE_DENSITY_SOLVER_TIMER
    std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
    if (this->density_solver_control.method == 0) {  // eigen_solver
        this->chemical_potential = this->eigen_solver.evaluate_chemical_potential(
                this->smearing, this->electron_charge, (T)this->spin.generate_smearing_coef());
    } else if (this->density_solver_control.method == 1) {  // density_matrix_solver
        this->chemical_potential = this->density_matrix_solver.evaluate_chemical_potential(
                this->smearing, this->electron_charge, (T)this->spin.generate_smearing_coef(),
                this->chemical_potential);
    } else {
        assert(this->density_solver_control.method == 0
            || this->density_solver_control.method == 1);
    }
    if (this->domain_vertices.get_comm_rank() == 0) {
        std::cout << "Chemical potential is " << this->chemical_potential << std::endl;
    }
    std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
    if (this->domain_vertices.get_comm_rank() == 0) {
        std::cout << "The evaluate_chemical_potential took " << Tools::time_cost(begin, end) << "." << std::endl;
    }
    #ifdef ENABLE_DENSITY_SOLVER_TIMER
        this->density_solver_timer.chemical_potential.stop();
    #endif //ENABLE_DENSITY_SOLVER_TIMER
    return this->chemical_potential;
}

template<typename T>
T& Density_solver<T>::evaluate_band_energy() {
    if (this->density_solver_control.method == 0) {  // eigen_solver
        this->band_energy = this->eigen_solver.evaluate_band_energy(this->smearing, this->chemical_potential, (T)this->spin.generate_smearing_coef());
    } else if (this->density_solver_control.method == 1) { // density matrix solver
        this->band_energy = this->density_matrix_solver.evaluate_band_energy(this->smearing, this->chemical_potential, (T)this->spin.generate_smearing_coef());
    } else {
        assert(this->density_solver_control.method == 0
            || this->density_solver_control.method == 1);
    }
    return this->band_energy;
}

template<typename T>
T& Density_solver<T>::evaluate_entropy_energy() {
    if (this->density_solver_control.method == 0) {  // eigen_solver
        this->entropy_energy = this->eigen_solver.evaluate_entropy_energy(this->smearing, this->chemical_potential, (T)this->spin.generate_smearing_coef());
    } else if (this->density_solver_control.method == 1) { // density matrix solver
        this->entropy_energy = this->density_matrix_solver.evaluate_entropy_energy(this->smearing, this->chemical_potential, (T)this->spin.generate_smearing_coef());
    } else {
        assert(this->density_solver_control.method == 0);
    }
    return this->entropy_energy;
}

template<typename T>
void Density_solver<T>::update_electron_density() {
    #ifdef ENABLE_DENSITY_SOLVER_TIMER
        this->density_solver_timer.update_density.start();
    #endif //ENABLE_DENSITY_SOLVER_TIMER
    assert(this->spin.get_spin_type() == 0);
    if (this->density_solver_control.method == 0) {  // eigen_solver
        this->eigen_solver.update_electron_density(this->electron_densities[0], this->smearing,
                                                   this->chemical_potential, (T)this->spin.generate_smearing_coef(),
                                                   this->mesh_control.delta_V, this->domain_band_mpi_package);
    } else if (this->density_solver_control.method == 1) {  // density_matrix_solver
        this->density_matrix_solver.update_electron_density(this->electron_densities[0], this->smearing,
                                                            this->chemical_potential, (T)this->spin.generate_smearing_coef(),
                                                            this->mesh_control.delta_V, this->domain_band_mpi_package);
    } else {
        assert(this->density_solver_control.method == 0
            || this->density_solver_control.method == 1);
    }
    #ifdef ENABLE_DENSITY_SOLVER_TIMER
        this->density_solver_timer.update_density.stop();
    #endif //ENABLE_DENSITY_SOLVER_TIMER
    return;
}

template<typename T>
void Density_solver<T>::cal_nonlocal_forces(Array_2D<T>& nonlocal_forces) const {
    if (this->density_solver_control.method == 0) { //eigen_solver
        this->eigen_solver.cal_nonlocal_forces(nonlocal_forces, this->chemical_potential, this->smearing, this->spin);
    } else if (this->density_solver_control.method == 1) { //density_matrix_solver
        this->density_matrix_solver.cal_nonlocal_forces(nonlocal_forces, this->chemical_potential, this->smearing,
                                                        this->spin, this->psp8_files);
    } else {
        assert(this->density_solver_control.eigen_solver_control.method == 0
            || this->density_solver_control.eigen_solver_control.method == 1);
    }
    return;
}

template<typename T>
void Density_solver<T>::print_eigens(const std::string& fname) const {
    if (this->density_solver_control.method == 0) {  // eigen_solver
        this->eigen_solver.print_eigens(this->chemical_potential, this->smearing,
                                   this->spin, fname);
    } else if (this->density_solver_control.method == 1) { // density_matrix_solver
        this->density_matrix_solver.print_eigens(this->chemical_potential, this->smearing,
                                   this->spin, fname);
    } else {
        assert(this->density_solver_control.method == 0 || this->density_solver_control.method == 1);
    }
    return;
}

template<typename T>
void Density_solver<T>::print_pdos(const std::string& fname) const {
    if (this->density_solver_control.method == 0) {  // eigen_solver
        this->eigen_solver.print_pdos(this->chemical_potential, this->spin, fname);
    } else if (this->density_solver_control.method == 1) { // density_matrix_solver
        this->density_matrix_solver.print_pdos(this->chemical_potential, this->spin, fname);
    } else {
        assert(this->density_solver_control.method == 0 || this->density_solver_control.method == 1);
    }
    return;
}

template<typename T>
double Density_solver<T>::evalutate_flops() {
    double flops = 0.0;
    if (this->density_solver_control.method == 0) {  // eigen_solver
        flops += this->eigen_solver.evalutate_flops();
    } else if (this->density_solver_control.method == 1) { // density_matrix_solver
        flops += this->density_matrix_solver.evalutate_flops();
    } else {
        assert(this->density_solver_control.method == 0 || this->density_solver_control.method == 1);
    }
    return flops;
}

template<typename T>
void Density_solver<T>::run(const std::vector<Array_3D<T>>& effective_potentail_locs) {
    #ifdef ENABLE_DENSITY_SOLVER_TIMER
        this->density_solver_timer.reset();
        this->density_solver_timer.density_solver.start();
    #endif //ENABLE_DENSITY_SOLVER_TIMER
    assert(this->spin.get_spin_type() == 0);
    const Array_3D<T>& effective_potentail_loc = effective_potentail_locs[0];
    std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
    #ifdef ENABLE_DENSITY_SOLVER_TIMER
        this->density_solver_timer.density_solver_kernel.start();
    #endif //ENABLE_DENSITY_SOLVER_TIMER
    if (this->density_solver_control.method == 0) {  // eigen_solver
        this->solve_eigen_problem(effective_potentail_loc);
    } else if (this->density_solver_control.method == 1) { // density_matrix_solver
        this->solve_density_matrix(effective_potentail_loc);
    } else {
        assert(this->density_solver_control.method == 0 || this->density_solver_control.method == 1);
    }
    #ifdef ENABLE_DENSITY_SOLVER_TIMER
        this->density_solver_timer.density_solver_kernel.stop();
    #endif //ENABLE_DENSITY_SOLVER_TIMER
    this->evaluate_chemical_potential();
    // this->evaluate_band_energy();
    // this->evaluate_entropy_energy();
    this->update_electron_density();
    std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
    if (this->domain_vertices.get_comm_rank() == 0) {
        std::cout << "The density_solver run took " << Tools::time_cost(begin, end) << "." << std::endl;
    }
    #ifdef ENABLE_DENSITY_SOLVER_TIMER
        this->density_solver_timer.density_solver.stop();
        if (this->domain_vertices.get_comm_rank() == 0) this->density_solver_timer.show();
    #endif //ENABLE_DENSITY_SOLVER_TIMER
    // #ifdef ENABLE_TIMER
    //     MPI_Barrier(this->domain_vertices.comm);
    //     const std::string dir_name = "TIMER";
    //     bool if_has_directory_root = false;
    //     std::filesystem::path dir_root(dir_name);
    //     if (this->domain_vertices.get_comm_rank() == 0) {
    //         if (!std::filesystem::exists(dir_root)) {
    //             if (!std::filesystem::create_directories(dir_root)) {
    //                 std::cerr << "Failed to create directory: " << dir_name << std::endl;
    //             } else {
    //                 if_has_directory_root = true;
    //             }
    //         } else {
    //             if_has_directory_root = true;
    //         }
    //     }
    //     MPI_Allreduce(MPI_IN_PLACE, &if_has_directory_root, 1, MPI_C_BOOL, MPI_LOR, this->domain_vertices.comm);
    //     if (!if_has_directory_root) return;
    //     uint comm_i = this->domain_vertices.get_active_comm_i();
    //     uint comm_j = this->domain_vertices.get_active_comm_j();
    //     uint comm_k = this->domain_vertices.get_active_comm_k();
    //     uint comm_b = this->domain_vertices.get_active_comm_b();
    //     char subdir_k[20];
    //     char subdir_j[20];
    //     char subdir_i[20];
    //     std::snprintf(subdir_k, sizeof(subdir_k), "comm_k_%d", comm_k);
    //     std::snprintf(subdir_j, sizeof(subdir_j), "comm_j_%d", comm_j);
    //     std::snprintf(subdir_i, sizeof(subdir_i), "comm_i_%d", comm_i);
    //     std::filesystem::path dir_k = dir_root / subdir_k;
    //     std::filesystem::path dir_j = dir_k / subdir_j;
    //     std::filesystem::path dir_i = dir_j / subdir_i;

    //     bool if_has_directory_k = false;
    //     if (comm_b == 0 && comm_i == 0 && comm_j == 0) {
    //         if (!std::filesystem::exists(dir_k)) {
    //             if (!std::filesystem::create_directories(dir_k)) {
    //                 std::cerr << "Failed to create directory: " << dir_k << std::endl;
    //             } else {
    //                 if_has_directory_k = true;
    //             }
    //         } else {
    //             if_has_directory_k = true;
    //         }
    //     }
    //     MPI_Allreduce(MPI_IN_PLACE, &if_has_directory_k, 1, MPI_C_BOOL, MPI_LOR, this->domain_vertices.get_domain_3d_comm());
    //     if (!if_has_directory_k) return;

    //     bool if_has_directory_j = false;
    //     if (comm_b == 0 && comm_i == 0) {
    //         if (!std::filesystem::exists(dir_j)) {
    //             if (!std::filesystem::create_directories(dir_j)) {
    //                 std::cerr << "Failed to create directory: " << dir_j << std::endl;
    //             } else {
    //                 if_has_directory_j = true;
    //             }
    //         } else {
    //             if_has_directory_j = true;
    //         }
    //     }
    //     MPI_Allreduce(MPI_IN_PLACE, &if_has_directory_j, 1, MPI_C_BOOL, MPI_LOR, this->domain_vertices.get_domain_3d_comm());
    //     if (!if_has_directory_j) return;

    //     bool if_has_directory_i = false;
    //     if (comm_b == 0) {
    //         if (!std::filesystem::exists(dir_i)) {
    //             if (!std::filesystem::create_directories(dir_i)) {
    //                 std::cerr << "Failed to create directory: " << dir_i << std::endl;
    //             } else {
    //                 if_has_directory_i = true;
    //             }
    //         } else {
    //             if_has_directory_i = true;
    //         }
    //     }
    //     MPI_Allreduce(MPI_IN_PLACE, &if_has_directory_i, 1, MPI_C_BOOL, MPI_LOR, this->domain_vertices.get_domain_3d_comm());
    //     if (!if_has_directory_i) return;
    //     // dir_i the final directory to write timer files
    //     std::string filename = "timer_rank_" + std::to_string(this->domain_vertices.get_comm_rank()) + ".txt";
    //     std::filesystem::path full_path = std::filesystem::path(dir_i) / filename;
    //     std::ofstream ofs(full_path, std::ios::app);
    //     if (!ofs.is_open()) {
    //         std::cerr << "Failed to open file: " << full_path << std::endl;
    //         return;
    //     }
    //     std::string hostname(256, '\0');
    //     gethostname(hostname.data(), hostname.size());
    //     ofs << "Hostname: " << hostname.c_str() << std::endl;
    //     for (uint ielement = 0; ielement < this->density_matrix_solver.xlsdft.local_element_num; ielement++) {
    //         ofs << "Element " << ielement << " in " << this->density_matrix_solver.xlsdft.local_element_num << ":" << std::endl;
    //         this->density_matrix_solver.xlsdft.eigen_solvers[ielement].chefsi.chefsi_timer.show(ofs);
    //         this->density_matrix_solver.xlsdft.eigen_solvers[ielement].eigen_solver_timer.show(ofs);
    //     }
    //     ofs << "Xlsdft::run" << std::endl;
    //     this->density_matrix_solver.xlsdft.xlsdft_timer.show(ofs);
    //     ofs << "Density_matrix_solver::run" << std::endl;
    //     this->density_matrix_solver.density_matrix_solver_timer.show(ofs);
    //     ofs << "Density_solver::run" << std::endl;
    //     this->density_solver_timer.show(ofs);
    //     ofs.close();
    //     MPI_Barrier(this->domain_vertices.comm);
    // #endif //ENABLE_TIMER
    return;
}

template<typename T>
void Density_solver<T>::init() {
    std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
    uint nspin = this->spin.generate_nspin();

    this->electron_density_init.reconstructor(this->domain_vertices.local_vertices, 0);
    if (nspin != 1) this->magnetization_z.reconstructor(this->domain_vertices.local_vertices, 0);
    const uint ntype = this->psp8_files.size();
    for (uint itype = 0; itype < ntype; itype++) {
        if(this->psp8_files[itype].fchrg > 1e-12) this->NLCC_flag = true;
    }
    if (this->NLCC_flag) {
        this->electron_density_core.reconstructor(this->domain_vertices.local_vertices, 0);
    }
    this->electron_densities.reserve(nspin);
    this->electron_densities_in.reserve(nspin);
    for (uint i = 0; i < nspin; i++) {
        this->electron_densities.emplace_back(this->domain_vertices.local_vertices, 0);
        this->electron_densities_in.emplace_back(this->domain_vertices.local_vertices, 0);
    }
    // method control
    if (this->density_solver_control.method == 0) { //EIGEN SOLVER METHOD
        // domain_vertices_with_band
        Vertices_4D shared_vertices_4d(this->domain_vertices.get_3D_shared_vertices(),
                                       this->density_solver_control.eigen_solver_control.nstates);
        this->domain_vertices_with_band.init(shared_vertices_4d, this->domain_vertices.comm);
        // domain_band_mpi_package
        this->domain_band_mpi_package.init();
        // exarr_mpi_package_with_band
        // bool is_periodic[4] = {this->mesh_control.is_periodic[0],
        //                        this->mesh_control.is_periodic[1],
        //                        this->mesh_control.is_periodic[2],
        //                        false};
        // int FDn[4] = {this->stencil.FDn, this->stencil.FDn, this->stencil.FDn, 0};
        // this->exarr_mpi_package_with_band.init(this->domain_vertices_with_band, is_periodic, FDn);
        this->eigen_solver.init();
        // this->effective_potential_nloc.init();
    } else if (this->density_solver_control.method == 1) { //density matrix METHOD
        // domain_vertices_with_band
        uint comm_ni = this->density_solver_control.density_matrix_solver_control.xlsdft_control.element_comm_numbers[0];
        uint comm_nj = this->density_solver_control.density_matrix_solver_control.xlsdft_control.element_comm_numbers[1];
        uint comm_nk = this->density_solver_control.density_matrix_solver_control.xlsdft_control.element_comm_numbers[2];
        uint comm_nijk = comm_ni * comm_nj * comm_nk;
        if ((int)comm_nijk > this->domain_vertices.get_comm_size()) {
            if (this->domain_vertices.get_comm_rank() == 0) {
                printf("ERROR::The xlsdft comm_[ni, nj, nk] = [%d, %d, %d].\n", comm_ni, comm_nj, comm_nk);
                printf("ERROR::The xlsdft comm size is %d which is bigger than the comm_world size %d.\n",
                        comm_nijk, this->domain_vertices.get_comm_size());
            }
            exit(EXIT_FAILURE);
        }
        uint comm_nb = this->domain_vertices.get_comm_size() / comm_nijk;
        Vertices_4D shared_vertices_4d(this->domain_vertices.get_3D_shared_vertices(), comm_nb);
        // this->domain_vertices_with_band.set_is_Col_Maj(false);
        this->domain_vertices_with_band.set_shared_vertices(shared_vertices_4d);
        this->domain_vertices_with_band.set_comm_ni(comm_ni);
        this->domain_vertices_with_band.set_comm_nj(comm_nj);
        this->domain_vertices_with_band.set_comm_nk(comm_nk);
        this->domain_vertices_with_band.set_comm_nb(comm_nb);
        this->domain_vertices_with_band.init(shared_vertices_4d, this->domain_vertices.comm);
        // domain_band_mpi_package
        this->domain_band_mpi_package.init();
        // density_matrix_solver
        this->density_matrix_solver.init(this->psp8_files);
    } else {
        assert(!"ONLY EIGEN SOLVER or DENSITY MATRIX METHOD SUPPORTED!");
    }
    this->generate_initial_electron_density();
    this->generate_electron_charge();

    const Vertices_3D& local_vertices = this->domain_vertices.local_vertices;
    const uint64_t ni = local_vertices.ni;
    const uint64_t nj = local_vertices.nj;
    const uint64_t nk = local_vertices.nk;

    
    // constexpr T elertron_coef = 1.0e-3;
    // constexpr T elertron_coef2 = 1.0e-3;
    // constexpr uint r = 5;
    // if (local_vertices.is == 0) {
    //     if (this->domain_vertices.get_comm_rank() == 0) {
    //         std::cout << "DEBUG:: elertron_coef = " << elertron_coef
    //                   << ", r = " << r << std::endl;
    //     }
    //     for (uint64_t jk = 0; jk < nj * nk; jk++) {
    //         T* rho_jk = this->electron_density_init.data + jk * ni;
    //         // for (uint i = 0; i < r; i++) {
    //         //     rho_jk[i] += elertron_coef * double(r - i)/ double(r);
    //         //     rho_jk[ni - i] -= elertron_coef * double(r - i)/ double(r);
    //         // }
    //         for (uint i = 0; i < r; i++) {
    //             rho_jk[i] += elertron_coef2 * double(i*i);
    //         }
    //     }
    // } else {
    //     for (uint64_t jk = 0; jk < nj * nk; jk++) {
    //         T* rho_jk = this->electron_density_init.data + jk * ni;
    //         // for (uint i = 0; i < r; i++) {
    //         //     rho_jk[i] -= elertron_coef * double(r - i)/ double(r);
    //         //     rho_jk[ni - i] += elertron_coef * double(r - i)/ double(r);
    //         // }
    //     }
    // }

    constexpr double coef[2016] = {
754520087.435003638268,
754520087.435003638268,
754520087.435003638268,
754520087.435003638268,
754520087.435003638268,
754520087.435003638268,
754520087.435003638268,
754509089.795458436012,
754496400.633131623268,
754482019.958423256874,
754465947.767220735550,
754448184.038670539856,
754428728.724143981934,
754407581.728058934212,
754384742.815235614777,
754360211.664189219475,
754333988.007883429527,
754306071.887687563896,
754276463.603801488876,
754245163.560785293579,
754212172.047216773033,
754177489.217241048813,
754141115.179893732071,
754103050.016285657883,
754063293.789235830307,
754021846.544804334641,
753978708.312783598900,
753933879.098997116089,
753887358.870795011520,
753839147.486559271812,
753789244.666654467583,
753737650.167973875999,
753684363.963249325752,
753629386.363847255707,
753572717.794306278229,
753514358.644286394119,
753454309.134868502617,
753392569.430736660957,
753329139.663581371307,
753264019.945900082588,
753197210.374033212662,
753128711.027856707573,
753058521.966278314590,
752986643.213250160217,
752913074.719412684441,
752837816.263568043709,
752760867.632247567177,
752682228.752394556999,
752601899.913113236427,
752519881.564495682716,
752436174.172223925591,
752350778.041669487953,
752263693.392045140266,
752174920.407717466354,
752084459.251119375229,
751992310.068330407143,
751898472.989756703377,
751802948.127325296402,
751705735.562623143196,
751606835.328792929649,
751506247.303284525871,
751403971.290786743164,
751300007.197089195251,
751194355.232222914696,
751087015.868091821671,
750977989.626360654831,
750867276.916320443153,
750754878.018945097923,
750640793.174899101257,
750525022.598075747490,
750407566.484879016876,
750288425.016602873802,
750167598.357632279396,
750045086.646780610085,
749920889.982730031013,
749795008.354899525642,
749667441.603777050972,
749538189.640522837639,
749407252.589234232903,
749274630.918645977974,
749140325.188491940498,
749004335.910368800163,
748866663.438112497330,
748727308.068133354187,
748586270.066349625587,
748443549.680454134941,
748299147.142456054688,
748153062.667383193970,
748005296.449602603912,
747855848.647553205490,
747704719.350368261337,
747551908.471037983894,
747397415.929213881493,
747241241.793450713158,
747083386.484802842140,
746923850.596141815186,
746762634.720273971558,
746599739.301160335541,
746435164.693728566170,
746268911.217822551727,
746100979.171123027802,
745931368.835696816444,
745760080.476810693741,
745587114.340792894363,
745412470.642622709274,
745236149.544514060020,
745058151.056032419205,
744878475.108161807060,
744697121.768217563629,
744514091.393870472908,
744329384.611848115921,
744143002.069423675537,
743954944.299277544022,
743765211.715796709061,
743573804.692224860191,
743380723.576916098595,
743185968.700913310051,
742989540.379996180534,
742791438.912494421005,
742591664.571167945862,
742390217.584825277328,
742187098.074322462082,
741982306.006571173668,
741775841.439553022385,
741567704.655722737312,
741357896.270596146584,
741146416.986384868622,
740933267.429922103882,
740718448.088784933090,
740501959.392465353012,
740283801.740627288818,
740063975.513947129250,
739842481.077461361885,
739619318.779459118843,
739394488.946524977684,
739167991.864795804024,
738939827.742488980293,
738709996.620327115059,
738478498.551967024803,
738245333.793967366219,
738010502.923415780067,
737774006.693597197533,
737535845.804319024086,
737296020.819387912750,
737054532.223484635353,
736811380.468301177025,
736566565.984882712364,
736320089.188042283058,
736071950.476756334305,
735822150.230566620827,
735570688.796668052673,
735317566.463231563568,
735062783.374794125557,
734806339.590865612030,
734548235.333925962448,
734288471.114635586739,
734027047.705781221390,
733763965.887098431587,
733499226.309812188148,
733232829.522220373154,
732964776.030154466629,
732695066.315543889999,
732423700.843687891960,
732150680.064239859581,
731876004.409200310707,
731599674.283959150314,
731321690.045947074890,
731042051.944174647331,
730760760.081333756447,
730477814.653721332550,
730193216.110161781311,
729906965.204658627510,
729619062.785951733589,
729329509.595763683319,
729038306.252575397491,
728745453.318398475647,
728450951.326753258705,
728154800.792479634285,
727857002.214621186256,
727557556.075417995453,
727256462.834246158600,
726953722.909989476204,
726649336.632617950439,
726343304.183264374733,
726035625.746524930000,
725726301.743702888489,
725415332.895609855652,
725102720.101812601089,
724788464.187391519547,
724472565.840381026268,
724155025.678845405579,
723835844.287883639336,
723515022.231694579124,
723192560.059308171272,
722868458.304323315620,
722542717.480040192604,
722215338.066954851151,
721886320.476524472237,
721555664.984767556190,
721223371.788889884949,
720889441.259466409683,
720553874.067459225655,
720216671.121907711029,
719877833.342830896378,
719537361.500083923340,
719195256.274206042290,
718851518.304108738899,
718506148.205645322800,
718159146.577613472939,
717810514.003862857819,
717460251.049987673759,
717108358.254465460777,
716754836.103647112846,
716399684.968396902084,
716042905.096065878868,
715684496.817018628120,
715324460.749283790588,
714962797.781374335289,
714599508.908630609512,
714234594.993743300438,
713868056.783708691597,
713499894.973331570625,
713130110.230319142342,
712758703.204114198685,
712385674.528655290604,
712011024.821781992912,
711634754.677464008331,
711256864.649770855904,
710877355.199189662933,
710496226.648971676826,
710113479.315219283104,
709729113.757569551468,
709343130.830566048622,
708955531.568689227104,
708566316.936793088913,
708175487.754524707794,
707783044.775558471680,
707388988.720047354698,
706993320.287731766701,
706596040.162223815918,
706197149.010877490044,
705796647.479851365089,
705394536.182838082314,
704990815.656374931335,
704585486.300404906273,
704178548.459189891815,
703770002.645821452141,
703359849.696950554848,
702948090.652878403664,
702534726.574037313461,
702119758.352035045624,
701703186.799299955368,
701285012.687597990036,
700865236.766611933708,
700443859.769788622856,
700020882.415461182594,
699596305.402579784393,
699170129.402088403702,
698742355.031139850616,
698312982.776951313019,
697882013.033229589462,
697449446.266501426697,
697015283.261975526810,
696579525.047140240669,
696142172.755389213562,
695703227.376074314117,
695262689.783921122551,
694820560.807160615921,
694376841.246969819069,
693931531.886051893234,
693484633.491855144501,
693036146.814283847809,
692586072.577980518341,
692134411.467646956444,
691681164.051229596138,
691226330.779396891594,
690769912.121526360512,
690311908.808190941811,
689852321.867392539978,
689391152.463845849037,
688928401.689871311188,
688464070.481996774673,
687998159.724258899689,
687530670.268292427063,
687061602.947025299072,
686590958.576822042465,
686118737.957758188248,
685644941.869739294052,
685169571.059656739235,
684692626.191558122635,
684214107.782403230667,
683734016.327707171440,
683252352.481030821800,
682769117.246547579765,
682284311.794910430908,
681797937.321117758751,
681309994.843904614449,
680820485.305918812752,
680329409.612215995789,
679836768.646748781204,
679342563.276560664177,
678846794.352356910706,
678349462.707440376282,
677850569.145604133606,
677350114.416995763779,
676848099.123087644577,
676344523.799186706543,
675839389.056324481964,
675332695.840031266212,
674824445.324045777321,
674314638.770551919937,
673803277.300305962563,
673290361.916785717010,
672775893.581387042999,
672259873.229161262512,
671742301.777363538742,
671223180.127984404564,
670702509.166153788567,
670180289.752353429794,
669656522.707261562347,
669131208.732797145844,
668604348.410385727882,
668075942.352273344994,
667545991.418286323547,
667014496.781217694283,
666481459.732503652573,
665946881.505379438400,
665410763.171171903610,
664873105.749466300011,
664333910.227783203125,
663793177.574133276939,
663250908.740880489349,
662707104.664128065109,
662161766.259225010872,
661614894.408082127571,
661066489.913049578667,
660516553.418124198914,
659965085.562547683716,
659412087.130559802055,
658857559.267652511597,
658301503.277754902840,
657743920.491031050682,
657184812.063699483871,
656624179.073213696480,
656062022.559930920601,
655498343.543164491653,
654933143.024969100952,
654366421.991793751717,
653798181.411679267883,
653228422.220701932907,
652657145.301959633827,
652084351.377259254456,
651510041.117183685303,
650934215.287836194038,
650356874.986037492752,
649778021.539415359497,
649197656.332165360451,
648615780.616832613945,
648032395.527327179909,
647447502.158528327942,
646861101.579521059990,
646273194.842637538910,
645683782.983746170998,
645092867.021203279495,
644500447.946575403214,
643906526.709035634995,
643311104.130022525787,
642714180.905694723129,
642115757.818428993225,
641515835.894947171211,
640914416.483895540237,
640311501.004603862762,
639707090.805310964584,
639101187.085001587868,
638493790.992376446724,
637884903.647411584854,
637274526.152537822723,
636662659.593336820602,
636049305.039110779762,
635434463.537386775017,
634818136.098204970360,
634200323.649459004402,
633581026.945283889771,
632960246.776138901711,
632337984.100031852722,
631714240.234217405319,
631089016.634357690811,
630462314.738757848740,
629834135.829285860062,
629204481.112309932709,
628573351.761311769485,
627940748.929242849350,
627306673.753451943398,
626671127.354625940323,
626034110.834600687027,
625395625.262039422989,
624755671.650879621506,
624114250.851059913635,
623471363.661818981171,
622827011.011203765869,
622181194.142939567566,
621533914.541873812675,
620885173.712361693382,
620234973.034647583961,
619583313.775265455246,
618930197.162266135216,
618275624.399988651276,
617619596.675712108612,
616962115.160839080811,
616303181.009371399879,
615642795.347996592522,
614980959.259910583496,
614317673.708139419556,
613652939.517619371414,
612986757.611615061760,
612319129.150376558304,
611650055.621266722679,
610979538.579859733582,
610307579.505480051041,
609634179.734255313873,
608959340.550373196602,
608283063.208879351616,
607605348.946833014488,
606926198.985612630844,
606245614.528966069221,
605563596.758271217346,
604880146.813918352127,
604195265.753218293190,
603508954.461482286453,
602821213.864664554596,
602132045.085805296898,
601441449.584944963455,
600749428.967831611633,
600055984.787906289101,
599361118.457811474800,
598664831.316200494766,
597967124.670671701431,
597267999.807506084442,
596567457.997157096863,
595865500.494702219963,
595162128.535437822342,
594457343.320186376572,
593751145.989812135696,
593043537.528597354889,
592334518.861957430840,
591624091.080073595047,
590912255.573551416397,
590199013.978248953819,
589484367.923876404762,
588768318.912374615669,
588050868.343887090683,
587332017.579283118248,
586611767.955776691437,
585890120.793900132179,
585167077.397866487503,
584442639.054149866104,
583716807.020616054535,
582989582.501948237419,
582260966.582660913467,
581530960.218177080154,
580799564.487375974655,
580066780.734366297722,
579332610.597126722336,
578597055.775225758553,
577860117.849007129669,
577121798.283433079720,
576382098.492821931839,
575641019.864843606949,
574898563.768947124481,
574154731.560088396072,
573409524.576423048973,
572662944.132030248642,
571914991.498150944710,
571165667.856703639030,
570414974.232274651527,
569662911.681161403656,
568909481.494413137436,
568154685.271178960800,
567398524.766980648041,
566641001.653727054596,
565882117.471282124519,
565121873.691163301468,
564360271.753428697586,
563597313.078903317451,
562832999.072306275368,
562067331.122542858124,
561300310.598087906837,
560531938.832454204559,
559762217.090403079987,
558991146.491638422012,
558218728.094114303589,
557444963.144176244736,
556669853.185389757156,
555893399.996037721634,
555115605.339136481285,
554336470.836586833000,
553555998.022020578384,
552774188.389571309090,
551991043.409726977348,
551206564.536920547485,
550420753.210024118423,
549633610.848765969276,
548845138.844430565834,
548055338.529383778572,
547264211.112017750740,
546471757.691231608391,
545677979.482792258263,
544882877.999760389328,
544086455.013824582100,
543288712.369773268700,
542489651.767087936401,
541689274.800950527191,
540887583.018077492714,
540084577.939855933189,
539280261.070345520973,
538474633.898548126221,
537667697.896021366119,
536859454.509793937206,
536049905.142927646637,
535239051.095836043358,
534426893.535725712776,
533613433.652756690979,
532798672.903155446053,
531982613.028240859509,
531165255.925787210464,
530346603.395154714584,
529526657.100932955742,
528705418.648242056370,
527882889.610749542713,
527059071.542339622974,
526233965.982055068016,
525407574.453190088272,
524579898.457252621651,
523750939.461300373077,
522920698.852116525173,
522089177.880104303360,
521256377.744115471840,
520422299.839055955410,
519586945.868667364120,
518750317.745300054550,
517912417.371477723122,
517073246.489195346832,
516232806.764024615288,
515391099.823153138161,
514548127.272303462029,
513703890.700161278248,
512858391.679836034775,
512011631.766115188599,
511163612.485054135323,
510314335.304212689400,
509463801.562716722488,
508612012.502575874329,
507758969.466884613037,
506904674.112914264202,
506049128.339622378349,
505192334.133114337921,
504334293.327253282070,
503475007.651603877544,
502614478.788179516792,
501752708.393236160278,
500889698.105462431908,
500025449.547978699207,
499159964.326396703720,
498293244.020789027214,
497425290.167107343674,
496556104.182631492615,
495685687.372624576092,
494814041.067792057991,
493941166.882537603378,
493067066.707985401154,
492191742.574938178062,
491315196.415737032890,
490437430.020797014236,
489558445.127815961838,
488678243.443198680878,
487796826.655107975006,
486914196.436094582081,
486030354.442092120647,
485145302.305272221565,
484259041.623343408108,
483371573.898696541786,
482482900.493986308575,
481593022.766797184944,
480701942.270174562931,
479809660.894492924213,
478916180.682085096836,
478021503.666957199574,
477125631.707831799984,
476228566.598678469658,
475330310.097978651524,
474430863.943732917309,
473530229.857172250748,
472628409.543872356415,
471725404.690993249416,
470821216.954696714878,
469915847.928593754768,
469009299.052804350853,
468101571.720587968826,
467192667.427100241184,
466282588.016839206219,
465371335.535386502743,
464458912.098221361637,
463545319.659145176411,
462630560.071571290493,
461714635.148803532124,
460797546.679991841316,
459879296.437402904034,
458959886.177349030972,
458039317.638485968113,
457117592.533084273338,
456194712.530803024769,
455270679.168240249157,
454345493.881694495678,
453419158.152767896652,
452491673.746643841267,
451563042.711951911449,
450633267.205435454845,
449702349.292547404766,
448770290.891418516636,
447837093.872682988644,
446902760.076974749565,
445967291.327207028866,
445030689.430353224277,
444092956.176550745964,
443154093.333858668804,
442214102.635418713093,
441272985.721429526806,
440330744.082314670086,
439387379.219648301601,
438442892.814878165722,
437497286.902556359768,
436550563.655469000340,
435602725.244067728519,
434653773.663958847523,
433703710.844714641571,
432752538.680124759674,
431800259.043959081173,
430846873.793665647507,
429892384.770378530025,
428936793.796423673630,
427980102.662829399109,
427022313.101095795631,
426063426.681340456009,
425103444.935203850269,
424142369.493970215321,
423180202.338369309902,
422216945.653671145439,
421252601.685098111629,
420287172.526666522026,
419320660.166597962379,
418353066.554201304913,
417384393.614386439323,
416414643.255069792271,
415443817.368218898773,
414471917.828545033932,
413498946.484186291695,
412524905.141480565071,
411549795.473086476326,
410573619.044489979744,
409596377.481072723866,
408618072.676865994930,
407638706.826204419136,
406658282.213169038296,
405676801.042474687099,
404694265.367652893066,
403710677.194686472416,
402726038.499988317490,
401740351.241476356983,
400753617.361399948597,
399765838.784901797771,
398777017.414402306080,
397787155.114247560501,
396796253.655823945999,
395804314.647750139236,
394811339.743038475513,
393817330.774076581001,
392822289.932978093624,
391826219.530999422073,
390829121.861077725887,
389830999.051276206970,
388831853.162766575813,
387831686.223082065582,
386830500.240042209625,
385828297.205706775188,
384825079.095446109772,
383820847.864280939102,
382815605.431872606277,
381809353.656098604202,
380802094.221606194973,
379793828.796076774597,
378784559.188958466053,
377774287.547445476055,
376763016.220914900303,
375750747.564050495625,
374737483.792996644974,
373723227.024235486984,
372707979.338390827179,
371691742.793377995491,
370674519.430853843689,
369656311.276606798172,
368637120.338326871395,
367616948.594599485397,
366595797.977340817451,
365573670.280606508255,
364550567.188363611698,
363526490.498521387577,
362501442.274077951908,
361475424.879448413849,
360448440.725026190281,
359420492.126989841461,
358391581.267454147339,
357361710.282755494118,
356330881.282219409943,
355299096.358055472374,
354266357.586806535721,
353232667.027826309204,
352198026.716945588589,
351162438.649173438549,
350125904.727555394173,
349088426.686145424843,
348050006.320770263672,
347010645.623937547207,
345970346.935703396797,
344929112.713265299797,
343886945.364527881145,
342843847.150048196316,
341799820.262948751450,
340754866.865165114403,
339708989.099187910557,
338662189.091854572296,
337614468.953548014164,
336565830.774610817432,
335516276.610062837601,
334465808.452876091003,
333414428.127067208290,
332362137.427635967731,
331308938.308843731880,
330254833.045826256275,
329199824.131614863873,
328143914.049699008465,
327087105.151540935040,
326029399.689600825310,
324970799.880042016506,
323911307.915438652039,
322850925.971841454506,
321789656.209440886974,
320727500.769573926926,
319664461.763880908489,
318600541.251351118088,
317535741.158899962902,
316470063.298892855644,
315403509.621156930923,
314336082.344556629658,
313267783.979026794434,
312198617.071467220783,
311128584.054642140865,
310057687.244212985039,
308985928.909250795841,
307913311.292793869972,
306839836.620427966118,
305765507.102439939976,
304690324.931874632835,
303614292.277662515640,
302537411.264440715313,
301459683.922458767891,
300381112.120584130287,
299301697.789519011974,
298221443.088503420353,
297140350.496730506420,
296058422.620556890965,
294975661.982748270035,
293892070.973930358887,
292807651.919644832611,
291722407.115202903748,
290636338.836215496063,
289549449.342588603497,
288461740.877628564835,
287373215.663032710552,
286283875.883173286915,
285193723.645907878876,
284102760.907716095448,
283010989.594939649105,
281918411.843573391438,
280825030.091814398766,
279730846.987155199051,
278635865.133183121681,
277540086.993352234364,
276443514.950761258602,
275346151.352578401566,
274247998.524264335632,
273149058.775215685368,
272049334.399519503117,
270948827.672084510326,
269847540.837828040123,
268745476.081573009491,
267642635.459762394428,
266539020.922704517841,
265434634.564146101475,
264329478.766470968723,
263223556.176248967648,
262116869.483310401440,
261009421.237356901169,
259901213.886168062687,
258792249.831366479397,
257682531.449793934822,
256572061.100914478302,
255460841.129187345505,
254348873.861654341221,
253236161.600203871727,
252122706.599856376648,
251008511.012605249882,
249893576.849939763546,
248777906.174682199955,
247661501.314761877060,
246544364.886969327927,
245426499.644822359085,
244307908.232495665550,
243188593.167794942856,
242068556.909148335457,
240947801.885313987732,
239826330.505889058113,
238704145.164863288403,
237581248.239719271660,
236457642.085235059261,
235333329.018694818020,
234208311.268306791782,
233082590.926146626472,
231956170.056859672070,
230829050.951018333435,
229701236.201192975044,
228572728.591179072857,
227443530.860048890114,
226313645.592829644680,
225183075.305573046207,
224051822.478640794754,
222919889.571698427200,
221787279.028225004673,
220653993.276276409626,
219520034.724220991135,
218385405.749899685383,
217250108.664680004120,
216114145.647618293762,
214977518.795600295067,
213840230.340819239616,
212702282.833894848824,
211563679.053306579590,
210424421.831646442413,
209284513.839713931084,
208143957.656041622162,
207002755.815327405930,
205860910.828449010849,
204718425.189081668854,
203575301.375665903091,
202431541.849009633064,
201287149.043720722198,
200142125.346678853035,
198996473.026895523071,
197850194.239809751511,
196703291.184104442596,
195555766.352627873421,
194407622.504389286041,
193258862.532110095024,
192109489.208535194397,
190959505.177818536758,
189808913.031844615936,
188657715.333400130272,
187505914.626740813255,
186353513.440600037575,
185200514.287544131279,
184046919.657273769379,
182892732.003144145012,
181737953.685162782669,
180582586.930647015572,
179426633.942800760269,
178270097.143448114395,
177112979.266842603683,
175955283.225151538849,
174797011.899610280991,
173638168.007238864899,
172478754.199383139610,
171318773.091319561005,
170158227.277719974518,
168997119.336757183075,
167835451.830761909485,
166673227.301626324654,
165510448.259665846825,
164347117.145647406578,
163183236.254231095314,
162018807.832015991211,
160853834.250235319138,
159688318.226824760437,
158522262.674001336098,
157355670.560190796852,
156188544.682876467705,
155020887.750518321991,
153852702.430828690529,
152683991.368271470070,
151514757.189981222153,
150345002.507230877876,
149174729.913464188576,
148003941.973356127739,
146832641.203658699989,
145660829.976529479027,
144488510.584729671478,
143315685.383581995964,
142142357.043844819069,
140968528.488059878349,
139794202.734308600426,
138619382.679811716080,
137444071.090758323669,
136268270.689783096313,
135091984.171715021133,
133915214.213726401329,
132737963.477164030075,
131560234.606884717941,
130382030.223915576935,
129203352.912055850029,
128024205.146767258644,
126844589.268411040306,
125664507.643215060234,
124483962.854567646980,
123302957.820407509804,
122121495.581562519073,
120939579.145739912987,
119757211.350717425346,
118574394.977196216583,
117391132.772399067879,
116207427.464300870895,
115023281.764685034752,
113838698.369259834290,
112653679.953876495361,
111468229.161314964294,
110282348.564810156822,
109096040.574069142342,
107909307.583209276199,
106722152.110134243965,
105534577.034201264381,
104346585.409084916115,
103158180.329746484756,
101969364.725038290024,
100780141.434188008308,
99590513.258949875832,
98400482.978473067284,
97210053.355226516724,
96019227.135866522789,
94828007.049389600754,
93636395.795830965042,
92444396.029072284698,
91252010.255156874657,
90059240.898757338524,
88866090.457548379898,
87672561.732660293579,
86478657.790758371353,
85284381.777461767197,
84089736.729982376099,
82894725.549357771873,
81699351.093945026398,
80503616.194270968437,
79307523.663517832756,
78111076.299060821533,
76914276.881602764130,
75717128.167890667915,
74519632.877089262009,
73321793.623155951500,
72123612.873765587807,
70925093.139436960220,
69726237.133564829826,
68527047.917549967766,
67327528.663441896439,
66127682.514591217041,
64927512.446074604988,
63727021.373750925064,
62526212.180620193481,
61325087.730454921722,
60123650.870710253716,
58921904.432260632515,
57719851.225459337234,
56517494.025157094002,
55314835.537343978882,
54111878.292821884155,
52908624.826286792755,
51705077.812765955925,
50501240.283769249916,
49297115.442735671997,
48092706.503329038620,
46888016.526456713676,
45683048.482893824577,
44477805.308273434639,
43272289.916205644608,
42066505.203755259514,
40860454.051671743393,
39654139.321973443031,
38447563.845224738121,
37240730.401250958443,
36033641.616024374962,
34826300.037342071533,
33618708.339663505554,
32410869.490676283836,
31202786.727158308029,
29994463.313483357430,
28785902.402225255966,
27577107.023551344872,
26368080.166512727737,
25158824.794778823853,
23949343.855271577835,
22739640.279132008553,
21529716.980154275894,
20319576.846683502197,
19109222.724216222763,
17898657.350874781609,
16687883.310312867165,
15476903.272756576538,
14265720.127372741699,
13054337.102025032043,
11842757.511284947395,
10630984.603453993797,
9419021.481931686401,
8206871.192071199417,
6994536.749599695206,
5782021.151655435562,
4569327.379852533340,
3356458.399120926857,
2143417.153301000595,
930206.548606038094,
-283170.579483151436,
-1496711.570323348045,
-2710413.756689548492,
-3924274.298973679543,
-5138290.021523714066,
-6352457.567943930626,
-7566773.608090281487,
-8781234.951650619507,
-9995838.495090484619,
-11210581.168941736221,
-12425459.925683498383,
-13640471.733707547188,
-14855613.577262043953,
-16070882.459349870682,
-17286275.414177060127,
-18501789.528586387634,
-19717422.035390257835,
-20933170.258894801140,
-22149031.382254362106,
-23365002.306670069695,
-24581079.655510067940,
-25797260.030785083771,
-27013540.147983074188,
-28229916.840121388435,
-29446386.982805609703,
-30662947.477203488350,
-31879595.241449117661,
-33096327.209095716476,
-34313140.331269502640,
-35530031.584257841110,
-36746997.989098072052,
-37964036.669450759888,
-39181144.907146334648,
-40398319.898794293404,
-41615558.615086317062,
-42832857.697548985481,
-44050213.690028429031,
-45267623.216453075409,
-46485083.036341547966,
-47702589.969385504723,
-48920140.864740371704,
-50137732.590765833855,
-51355362.031454682350,
-52573026.087693572044,
-53790721.682373762131,
-55008445.777650356293,
-56226195.413347482681,
-57443967.791356325150,
-58661760.115110516548,
-59879569.378991961479,
-61097392.265240907669,
-62315225.267375588417,
-63533064.934191942215,
-64750907.950233101845,
-65968751.079005360603,
-67186591.117965102196,
-68404424.885819435120,
-69622249.217054605484,
-70840060.961696147919,
-72057856.989232063293,
-73275634.200737595558,
-74493389.557805418968,
-75711120.159814357758,
-76928823.199076771736,
-78146495.706852078438,
-79364134.427775979042,
-80581735.843165040016,
-81799296.418173551559,
-83016812.751131296158,
-84234281.541933894157,
-85451699.533852577209,
-86669063.494669437408,
-87886370.209398150444,
-89103616.478430271149,
-90320799.120377898216,
-91537914.980574607849,
-92754960.955948352814,
-93971934.055773735046,
-95188831.420697450638,
-96405650.105848550797,
-97622386.888491630554,
-98839038.265562057495,
-100055600.629125833511,
-101272070.497735857964,
-102488444.506821393967,
-103704719.345768928528,
-104920891.731520891190,
-106136958.399364352226,
-107352916.099733471870,
-108568761.599644422531,
-109784491.689010024071,
-111000103.197712182999,
-112215593.045111060143,
-113430958.293277978897,
-114646196.012676715851,
-115861303.035779953003,
-117076275.898229718208,
-118291110.951099991798,
-119505804.613435983658,
-120720353.447028994560,
-121934754.082236289978,
-123149003.183262825012,
-124363097.434654355049,
-125577033.536748528481,
-126790808.205403208733,
-128004418.176712155342,
-129217860.218671679497,
-130431131.168533086777,
-131644227.997018337250,
-132857147.754879832268,
-134069887.329296827316,
-135282443.301181793213,
-136494812.018021583557,
-137706989.803045034409,
-138918973.135643124580,
-140130758.583828449249,
-141342342.757999062538,
-142553722.291913509369,
-143764893.836380720139,
-144975854.057650208473,
-146186599.640412569046,
-147397127.297211885452,
-148607433.794569849968,
-149817516.024272203445,
-151027370.980387926102,
-152236995.582921981812,
-153446386.441051363945,
-154655539.914662122726,
-155864452.254744291306,
-157073119.854423522949,
-158281539.221102595329,
-159489706.910928964615,
-160697619.506927609444,
-161905273.610149145126,
-163112665.837050318718,
-164319792.820620179176,
-165526651.218033432961,
-166733237.726041436195,
-167939549.145173788071,
-169145582.402242183685,
-170351334.426354885101,
-171556801.895466208458,
-172761981.190986394882,
-173966868.530857801437,
-175171460.199361085892,
-176375752.634701371193,
-177579742.334262013435,
-178783425.828915119171,
-179986799.669098496437,
-181189860.421190261841,
-182392604.667323350906,
-183595029.010451436043,
-184797130.085754752159,
-185998904.604283452034,
-187200349.416282653809,
-188401461.423683524132,
-189602237.373808145523,
-190802673.680053234100,
-192002766.559317588806,
-193202512.195279836655,
-194401906.943857550621,
-195600947.241870403290,
-196799629.566432595253,
-197997950.416956305504,
-199195906.309788942337,
-200393493.776645183563,
-201590709.367313623428,
-202787549.659723281860,
-203984011.283706665039,
-205180091.002765297890,
-206375785.669659614563,
-207571092.073484897614,
-208766006.683879613876,
-209960525.727223157883,
-211154645.319972872734,
-212348361.716697335243,
-213541671.291808247566,
-214734570.466304302216,
-215927055.688407659531,
-217119123.424522757530,
-218310770.156980633736,
-219501992.384875774384,
-220692786.632334351540,
-221883149.462482333183,
-223073077.554579257965,
-224262567.708489775658,
-225451616.702863693237,
-226640221.067528247833,
-227828377.023150682449,
-229016080.660837650299,
-230203328.130524635315,
-231390115.743993520737,
-232576439.866329550743,
-233762296.895298719406,
-234947683.247745871544,
-236132595.356956243515,
-237317029.672721028328,
-238500982.666204929352,
-239684450.843133568764,
-240867430.791803359985,
-242049919.259844660759,
-243231912.990969777107,
-244413408.575986504555,
-245594402.244083285332,
-246774890.075631618500,
-247954868.134229540825,
-249134332.658152341843,
-250313279.962239027023,
-251491706.398463368416,
-252669608.339239120483,
-253846982.169237375259,
-255023824.280551195145,
-256200131.068659782410,
-257375898.929785132408,
-258551124.260755062103,
-259725803.459398150444,
-260899932.925624489784,
-262073509.063411712646,
-263246528.283780097961,
-264418987.007886767387,
-265590881.667922139168,
-266762208.702872276306,
-267932964.549490690231,
-269103145.638813495636,
-270272748.413683295250,
-271441769.381154060364,
-272610205.220639944077,
-273778053.018297076225,
-274945310.357896089554,
-276111974.820216894150,
-277278043.437626600266,
-278443512.381141304970,
-279608377.121953606606,
-280772632.924596071243,
-281936275.431367516518,
-283099300.776558160782,
-284261705.328957557678,
-285423485.549408912659,
-286584637.923053264618,
-287745158.933234691620,
-288905045.060739278793,
-290064292.792769908905,
-291222898.630537986755,
-292380859.091889142990,
-293538170.711088180542,
-294694830.038499593735,
-295850833.640501737595,
-297006178.098285317421,
-298160860.001744031906,
-299314875.934054255486,
-300468222.452462077141,
-301620896.082963466644,
-302772893.335084795952,
-303924210.720751047134,
-305074844.764804244041,
-306224792.008080720901,
-307374049.007780671120,
-308522612.337691545486,
-309670478.588770747185,
-310817644.367506146431,
-311964106.289954066277,
-313109860.972198724747,
-314254905.024708628654,
-315399235.065941452980,
-316542847.768762826920,
-317685739.958569049835,
-318827908.824149608612,
-319969352.089562773705,
-321110067.544772267342,
-322250052.511384129524,
-323389303.455772042274,
-324527816.114747643471,
-325665585.912865996361,
-326802608.600987792015,
-327938880.438455462456,
-329074397.953354716301,
-330209157.778888344765,
-331343156.579472422600,
-332476391.019362807274,
-333608857.759552836418,
-334740553.466249108315,
-335871474.818859696388,
-337001618.513623595238,
-338130981.263507485390,
-339259559.797626614571,
-340387350.861284613609,
-341514351.214963555336,
-342640557.628657460213,
-343765966.867182374001,
-344890575.670753121376,
-346014380.747903227806,
-347137378.789016366005,
-348259566.485653042793,
-349380940.541802287102,
-350501497.677233099937,
-351621234.627877593040,
-352740148.145997643471,
-353858235.000794291496,
-354975491.977488160133,
-356091915.871986269951,
-357207503.481825709343,
-358322251.599496722221,
-359436157.023034691811,
-360549216.599246144295,
-361661427.314783453941,
-362772786.500665545464,
-363883292.016962409019,
-364992941.866521239281,
-366101733.594786524773,
-367209663.925905823708,
-368316728.817631840706,
-369422923.885532259941,
-370528245.008646845818,
-371632688.594815850258,
-372736251.338685393333,
-373838930.049408555031,
-374940721.572181105614,
-376041622.753176093102,
-377141630.434159398079,
-378240741.460589051247,
-379338952.690163016319,
-380436260.997078537941,
-381532663.272365927696,
-382628156.423227667809,
-383722737.373111128807,
-384816403.061002373695,
-385909150.436635613441,
-387000976.447198987007,
-388091878.017718434334,
-389181852.041136145592,
-390270895.389552474022,
-391359004.933873534203,
-392446177.556327700615,
-393532410.154772877693,
-394617699.643301129341,
-395702042.952210783958,
-396785437.028590083122,
-397867878.835861325264,
-398949365.349273800850,
-400029893.546985030174,
-401109460.402383446693,
-402188062.891324877739,
-403265698.029759287834,
-404342362.956517815590,
-405418055.117497086525,
-406492772.481955409050,
-407566513.254492878914,
-408639275.253007531166,
-409711055.512513041496,
-410781850.248178362846,
-411851655.279828906059,
-412920466.594895243645,
-413988280.719921708107,
-415055094.503302216530,
-416120904.924078106880,
-417185709.004345059395,
-418249503.770436644554,
-419312286.243815541267,
-420374053.449563622475,
-421434802.424705147743,
-422494530.221731543541,
-423553233.910130858421,
-424610910.575365424156,
-425667557.318764805794,
-426723171.257825255394,
-427777749.521667838097,
-428831289.238750815392,
-429883787.518234848976,
-430935241.437937378883,
-431985648.051885008812,
-433035004.410508275032,
-434083307.574449896812,
-435130554.618951678276,
-436176742.636500239372,
-437221868.736319661140,
-438265930.043553709984,
-439308923.700130581856,
-440350846.860797762871,
-441391696.683853507042,
-442431470.322660088539,
-443470164.930577158928,
-444507777.693986296654,
-445544305.908201098442,
-446579747.137878537178,
-447614099.469426989555,
-448647361.282499194145,
-449679530.667321801186,
-450710604.956767201424,
-451740580.649344563484,
-452769453.757421374321,
-453797220.398106455803,
-454823877.207335114479,
-455849421.184519886971,
-456873849.477331519127,
-457897159.285289883614,
-458919347.815312504768,
-459940412.269627928734,
-460960349.852466225624,
-461979157.779192090034,
-462996833.280192971230,
-464013373.602804064751,
-465028776.010643601418,
-466043037.783610701561,
-467056156.217546343803,
-468068128.620744347572,
-469078952.303606152534,
-470088624.559595704079,
-471097142.650766253471,
-472104503.813722491264,
-473110705.278933644295,
-474115744.285017132759,
-475119618.086078763008,
-476122323.952910542488,
-477123859.171884655952,
-478124221.046928286552,
-479123406.898674130440,
-480121414.061177134514,
-481118239.873342871666,
-482113881.670896887779,
-483108336.788012385368,
-484101602.587425351143,
-485093676.530859589577,
-486084556.333656907082,
-487074240.218649268150,
-488062726.753834605217,
-489050014.239435076714,
-490036100.262263417244,
-491020981.557097077370,
-492004654.337521672249,
-492987114.864175915718,
-493968359.913992524147,
-494948386.648382544518,
-495927192.388327479362,
-496904774.513041615486,
-497881130.411440014839,
-498856257.467496275902,
-499830153.065183997154,
-500802814.597792029381,
-501774239.474626660347,
-502744425.121614813805,
-503713368.980874419212,
-504681068.511015057564,
-505647521.187301039696,
-506612724.497376084328,
-507576675.932038187981,
-508539372.967479348183,
-509500813.048843026161,
-510460993.594673514366,
-511419912.015497803688,
-512377565.729370474815,
-513333952.169844031334,
-514289068.786356329918,
-515242913.043872475624,
-516195482.424827933311,
-517146774.428456425667,
-518096786.567917943001,
-519045516.362433552742,
-519992961.328403830528,
-520939118.979199290276,
-521883986.850899577141,
-522827562.565694451332,
-523769843.969148039818,
-524710829.377828717232,
-525650517.534386992455,
-526588906.985213398933,
-527525995.625641703606,
-528461780.468871712685,
-529396257.967060208321,
-530329424.505300879478,
-531261276.967058539391,
-532191812.654960989952,
-533121029.055919766426,
-534048923.724838137627,
-534975494.231009125710,
-535900738.139206528664,
-536824653.013445973396,
-537747236.425460219383,
-538668485.962335944176,
-539588399.227981448174,
-540506973.842575430870,
-541424207.443138718605,
-542340097.682204604149,
-543254642.226610302925,
-544167838.748612284660,
-545079684.908232092857,
-545990178.335210204124,
-546899316.631230473518,
-547807097.387408137321,
-548713518.200731873512,
-549618576.682096838951,
-550522270.459033846855,
-551424597.174915671349,
-552325554.490253567696,
-553225140.082868218422,
-554123351.645092129707,
-555020186.875908255577,
-555915643.471835732460,
-556809719.124932885170,
-557702411.544323801994,
-558593718.514845728874,
-559483638.016124606133,
-560372168.470960974693,
-561259308.763146996498,
-562145057.693647503853,
-563029413.445853114128,
-563912373.333617568016,
-564793934.035673975945,
-565674092.095359444618,
-566552844.492941021919,
-567430188.670989871025,
-568306122.279657959938,
-569180643.048063874245,
-570053748.724345564842,
-570925437.053597569466,
-571795705.779606938362,
-572664552.653691649437,
-573531975.441091179848,
-574397971.924325585365,
-575262539.901949763298,
-576125677.189082264900,
-576987381.616566538811,
-577847651.029755949974,
-578706483.281240105629,
-579563876.214221835136,
-580419827.643697381020,
-581274335.354777455330,
-582127397.118471980095,
-582979010.710412621498,
-583829173.920640826225,
-584677884.554888367653,
-585525140.434747815132,
-586370939.398856520653,
-587215279.302493929863,
-588058158.016689419746,
-588899573.420609116554,
-589739523.392052292824,
-590578005.803429722786,
-591415018.539405465126,
-592250559.549287199974,
-593084626.954493403435,
-593917219.282719492912,
-594748335.557786583900,
-595577974.806349396706,
-596406135.503163695335,
-597232815.265063405037,
-598058011.005565524101,
-598881719.433680653572,
-599703937.632314562798,
-600524663.178140044212,
-601343893.882243514061,
-602161627.648203969002,
-602977862.403890728951,
-603792596.075184941292,
-604605826.585897088051,
-605417551.865870118141,
-606227769.859140515327,
-607036478.526946902275,
-607843675.847060084343,
-608649359.813501477242,
-609453528.436521887779,
-610256179.741218209267,
-611057311.760412812233,
-611856922.518515229225,
-612655010.013893008232,
-613451572.214167952538,
-614246607.071067929268,
-615040112.539602875710,
-615832086.588508486748,
-616622527.202303051949,
-617411432.381538271904,
-618198800.143647074699,
-618984628.522868275642,
-619768915.568985342979,
-620551659.341165184975,
-621332857.898763298988,
-622112509.296447157860,
-622890611.598060011864,
-623667162.924737095833,
-624442161.558963418007,
-625215606.163148760796,
-625987495.927265524864,
-626757830.068338990211,
-627526607.307165503502,
-628293825.499261021614,
-629059481.791267752647,
-629823573.051450848579,
-630586096.506141066551,
-631347049.880555987358,
-632106431.154759526253,
-632864238.409034609795,
-633620469.752725481987,
-634375123.293649077415,
-635128197.136054635048,
-635879689.388979554176,
-636629598.175125241280,
-637377921.633419632912,
-638124657.919623970985,
-638869805.205797553062,
-639613361.679674506187,
-640355325.544783949852,
-641095695.014017939568,
-641834468.295088648796,
-642571643.570781588554,
-643307218.992299199104,
-644041192.693431973457,
-644773562.808385491371,
-645504327.484233260155,
-646233484.883711695671,
-646961033.186192154884,
-647686970.587107300758,
-648411295.299369454384,
-649134005.551315426826,
-649855099.582144856453,
-650574575.631039977074,
-651292431.931866288185,
-652008666.724544167519,
-652723278.298452258110,
-653436265.083376526833,
-654147625.852011799812,
-654857359.909834027290,
-655565466.700618386269,
-656271945.215386748314,
-656976793.621297955513,
-657680009.321798443794,
-658381589.373157620430,
-659081531.098923563957,
-659779832.349458575249,
-660476491.261746764183,
-661171506.087161421776,
-661864875.112648844719,
-662556596.625407338142,
-663246668.909522891045,
-663935090.253817915916,
-664621858.958992123604,
-665306973.342589020729,
-665990431.739155888557,
-666672232.498807311058,
-667352373.987889170647,
-668030854.588403344154,
-668707672.692656636238,
-669382826.690258622169,
-670056314.949057936668,
-670728135.804925799370,
-671398287.573034644127,
-672066768.566841959953,
-672733577.111417889595,
-673398711.547698855400,
-674062170.232899546623,
-674723951.540510296822,
-675384053.860963225365,
-676042475.601266980171,
-676699215.179226517677,
-677354271.015235543251,
-678007641.524423003197,
-678659325.124047160149,
-679309320.272559523582,
-679957625.551855444908,
-680604239.850312590599,
-681249162.579470753670,
-681892393.389424443245,
-682533931.540706038475,
-683173775.513499617577,
-683811922.967064976692,
-684448371.164748787880,
-685083117.534440636635,
-685716160.044904828072,
-686347496.986808657646,
-686977126.782424330711,
-687605047.896917223930,
-688231258.799105048180,
-688855757.953698277473,
-689478543.828252911568,
-690099614.902762532234,
-690718969.673261761665,
-691336606.652069449425,
-691952524.368473887444,
-692566721.367639422417,
-693179196.210511803627,
-693789947.470013022423,
-694398973.717097640038,
-695006273.502196907997,
-695611845.343643307686,
-696215687.737693667412,
-696817799.178252339363,
-697418178.169153094292,
-698016823.230560660362,
-698613732.898272871971,
-699208905.724274992943,
-699802340.277207493782,
-700394035.142482399940,
-700983988.917904973030,
-701572200.205370783806,
-702158667.602356791496,
-702743389.706452488899,
-703326365.151371836662,
-703907592.685702443123,
-704487071.341661572456,
-705064800.680098176003,
-705640780.521284937859,
-706215010.363799214363,
-706787488.928976178169,
-707358214.115301251411,
-707927183.365109562874,
-708494394.263962864876,
-709059844.920442700386,
-709623533.789368033409,
-710185459.467261195183,
-710745620.599275469780,
-711304015.836015820503,
-711860643.823415398598,
-712415503.209223866463,
-712968592.651494383812,
-713519910.824108481407,
-714069456.417914748192,
-714617228.139974474907,
-715163224.714170575142,
-715707444.880344748497,
-716249887.389879345894,
-716790550.995615124702,
-717329434.432486176491,
-717866536.403812766075,
-718401855.588202595711,
-718935390.659024357796,
-719467140.298928618431,
-719997103.205850720406,
-720525278.094085574150,
-721051663.694169163704,
-721576258.753035902977,
-722099062.034565091133,
-722620072.316033720970,
-723139288.379040598869,
-723656709.002062201500,
-724172332.962734341621,
-724686159.066616892815,
-725198186.218312621117,
-725708413.574551224709,
-726216840.801504731178,
-726723467.907575726509,
-727228294.639528632164,
-727731320.027024149895,
-728232542.250179886818,
-728731958.963292002678,
-729229567.872199654579,
-729725367.195596337318,
-730219355.537134051323,
-730711531.660138249397,
-731201894.386897206306,
-731690442.549026846886,
-732177174.973017811775,
-732662090.485834240913,
-733145187.924029946327,
-733626466.139708161354,
-734105924.001944184303,
-734583560.395660281181,
-735059374.222464919090,
-735533364.399546504021,
-736005529.857766747475,
-736475869.531415104866,
-736944382.339598298073,
-737411067.170463204384,
-737875922.885181784630,
-738338948.337056040764,
-738800142.387580275536,
-739259503.912789225578,
-739717031.804923176765,
-740172724.973114132881,
-740626582.342682242393,
-741078602.855881333351,
-741528785.469139933586,
-741977129.144439101219,
-742423632.839952588081,
-742868295.510872244835,
-743311116.135542511940,
-743752093.778419137001,
-744191227.727712035179,
-744628517.743728756905,
-745063964.013259053230,
-745497566.525160908699,
-745929324.619427084923,
-746359236.753899216652,
-746787300.823769927025,
-747213514.656781792641,
-747637876.579558014870,
-748060385.337783217430,
-748481039.861218571663,
-748899839.146882414818,
-749316782.205571532249,
-749731868.044148564339,
-750145095.668903470039,
-750556464.095509409904,
-750965972.354471564293,
-751373619.493284821510,
-751779404.575508952141,
-752183326.681176304817,
-752585384.906306624413,
-752985578.360278010368,
-753383906.157693982124,
-753780367.401223063469,
-754174961.164368987083,
-754567686.492008328438,
-754958542.417907118797,
-755347527.981571793556,
-755734642.237059235573,
-756119884.254642128944,
-756503253.121131300926,
-756884747.940349698067,
-757264367.832550406456,
-757642111.932913184166,
-758017979.384282231331,
-758391969.326613068581,
-758764080.896304488182,
-759134313.248674988747,
-759502665.618921399117,
-759869137.448259711266,
-760233728.635358214378,
-760596439.519591927528,
-760957270.319291710854,
-761316220.611727118492,
-761673289.103366971016,
-762028473.891439557076,
-762381772.974306225777,
-762733184.809068799019,
-763082708.299760937691,
-763430342.547438740730,
-763776086.727715373039,
-764119940.032778620720,
-764461901.651097416878,
-764801970.769403338432,
-765140146.582564949989,
-765476428.299733042717,
-765810815.146571516991,
-766143306.365822911263,
-766473901.216032862663,
-766802598.971953749657,
-767129398.922838568687,
-767454300.364017367363,
-767777302.580465674400,
-768098404.828417658806,
-768417606.334602952003,
-768734906.313237071037,
-769050303.983653426170,
-769363798.579325079918,
-769675389.349464058876,
-769985075.559841513634,
-770292856.492193102837,
-770598731.444984078407,
-770902699.732716441154,
-771204760.678254723549,
-771504913.603098273277,
-771803157.824115633965,
-772099492.671591639519,
-772393917.544436335564,
-772686432.022479891777,
-772977036.109812140465,
-773265730.290481686592,
-773552515.014061331749,
-773837390.150790572166,
-774120354.708468079567,
-774401407.014715313911,
-774680545.228336215019,
-774957767.908351302147,
-775233074.094956755638,
-775506463.051010966301,
-775777934.126541495323,
-776047486.694013237953,
-776315120.123282790184,
-776580833.781259417534,
-776844627.040968060493,
-777106499.289183974266,
-777366449.929664731026,
-777624478.383389592171,
-777880584.087015271187,
-778134766.493328452110,
-778387025.070607781410,
-778637359.294595360756,
-778885768.632769703865,
-779132252.526545643806,
-779376810.386226534843,
-779619441.606835246086,
-779860145.586261391640,
-780098921.736024975777,
-780335769.484147429466,
-780570688.274227023125,
-780803677.566606402397,
-781034736.839078307152,
-781263865.584753870964,
-781491063.305753111839,
-781716329.503994584084,
-781939663.675510525703,
-782161065.325971484184,
-782380534.020177721977,
-782598069.483564734459,
-782813671.821426987648,
-783027341.665508866310,
-783239079.676257729530,
-783448886.018997073174,
-783656759.994577050209,
-783862700.192257523537,
-784066704.925714135170,
-784268772.863045811653,
-784468903.172258734703,
-784667095.276464581490,
-784863348.698235869408,
-785057662.988580346107,
-785250037.697329640388,
-785440472.371286749840,
-785628966.562883496284,
-785815519.837651371956,
-786000131.778096556664,
-786182801.982931494713,
-786363530.067159533501,
-786542315.662067294121,
-786719158.413903117180,
-786894057.978715300560,
-787067014.007377743721,
-787238026.125647187233,
-787407093.927539706230,
-787574216.989447236061,
-787739394.888575673103,
-787902627.214722037315,
-788063913.573773264885,
-788223253.587915539742,
-788380646.895526528358,
-788536093.151814103127,
-788689592.028833508492,
-788841143.208080887794,
-788990746.371535420418,
-789138401.196369290352,
-789284107.365736842155,
-789427864.611382365227,
-789569672.805281758308,
-789709532.162531018257,
-789847443.433287978172,
-789983407.501742005348,
-790117424.804825425148,
-790249494.952145457268,
-790379616.792842030525,
-790507788.823813319206,
-790634009.812711834908,
-790758279.051782011986,
-790880596.121533036232,
-791000960.715838074684,
-791119372.564352393150,
-791235831.397607445717,
-791350336.942616820335,
-791462888.931325078011,
-791573487.107866644859,
-791682131.233352303505,
-791788821.085761666298,
-791893556.458971619606,
-791996337.163545727730,
-792097163.024847388268,
-792196033.878543734550,
-792292949.557052493095,
-792387909.869576096535,
-792480914.592857241631,
-792571963.484285235405,
-792661056.300915122032,
-792748192.811786055565,
-792833372.801805377007,
-792916596.071625828743,
-792997862.438249230385,
-793077171.735641837120,
-793154523.814257502556,
-793229918.535658717155,
-793303355.763267636299,
-793374835.356337904930,
-793444357.177644610405,
-793511921.133157134056,
-793577527.258747696877,
-793641175.913118958473,
-793702867.979269385338,
-793762604.542799830437,
-793820386.268641352654,
-793876213.025208592415,
-793930083.876684546471,
-793981997.520648360252,
-794031952.857354760170,
-794079949.325836300850,
-794125986.671229720116,
-794170064.763576388359,
-794212183.513064742088,
-794252342.832625269890,
-794290542.630604147911,
-794326782.818112492561,
-794361063.317208647728,
-794393384.066693425179,
-794423745.022443175316,
-794452146.156511187553,
-794452146.156511187553,
-794452146.156511187553,
-794452146.156511187553
    };
    constexpr T elertron_coef = 2.5e-12;
    constexpr uint r = 2016;
    if (local_vertices.is == 0) {
        if (this->domain_vertices.get_comm_rank() == 0) {
            std::cout << "DEBUG:: elertron_coef = " << elertron_coef
                      << ", r = " << r << std::endl;
        }
        for (uint64_t jk = 0; jk < nj * nk; jk++) {
            T* rho_jk = this->electron_density_init.data + jk * ni;
            for (uint i = 0; i < r; i++) {
                rho_jk[i] += elertron_coef * coef[i];
            }
        }
    } else {
        for (uint64_t jk = 0; jk < nj * nk; jk++) {
            T* rho_jk = this->electron_density_init.data + jk * ni;
            for (uint i = 0; i < r; i++) {
                rho_jk[ni - i] += elertron_coef * coef[i];
            }
        }
    }

    std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
    if (this->domain_vertices.get_comm_rank() == 0) {
        std::cout << "The density_solver init took " << Tools::time_cost(begin, end) << "." << std::endl;
    }
    return;
}

template<typename T>
template<typename T2>
void Density_solver<T>::init(const Density_solver<T2>& density_solver) {
    this->chemical_potential = (T)density_solver.chemical_potential;
    this->electron_charge = (T)density_solver.electron_charge;
    this->band_energy = (T)density_solver.band_energy;
    this->entropy_energy = (T)density_solver.entropy_energy;
    this->electron_density_init.deepcopy(std::move(density_solver.electron_density_init.as_type(this->electron_density_init.data)));
    this->magnetization_z.deepcopy(density_solver.magnetization_z.as_type(this->magnetization_z.data));
    this->NLCC_flag = density_solver.NLCC_flag;
    if (this->NLCC_flag) {
        this->electron_density_core.deepcopy(
            std::move(density_solver.electron_density_core.as_type(this->electron_density_core.data)));
    }
    uint nspin = this->spin.generate_nspin();
    std::vector<Array_3D<T>>().swap(this->electron_densities);
    std::vector<Array_3D<T>>().swap(this->electron_densities_in);
    this->electron_densities.reserve(nspin);
    this->electron_densities_in.reserve(nspin);
    for (uint i = 0; i < nspin; i++) {
        this->electron_densities.emplace_back(density_solver.electron_densities[i].as_type(&(this->chemical_potential)));
        this->electron_densities_in.emplace_back(density_solver.electron_densities_in[i].as_type(&(this->chemical_potential)));
    }
    // this->smearing.init(density_solver.smearing);
    // this->effective_potential_nloc.init(density_solver.effective_potential_nloc);
    this->domain_vertices_with_band.init(density_solver.domain_vertices_with_band);
    this->domain_band_mpi_package.init(density_solver.domain_band_mpi_package);
    if (this->density_solver_control.method == 0) { //EIGEN SOLVER METHOD
        this->eigen_solver.init(density_solver.eigen_solver);
    } else if (this->density_solver_control.method == 1) { //density matrix METHOD
        this->density_matrix_solver.init(density_solver.density_matrix_solver);
    } else {
        assert(!"ONLY EIGEN SOLVER or DENSITY MATRIX METHOD SUPPORTED!");
    }
    // this->exarr_mpi_package_with_band.init(density_solver.exarr_mpi_package_with_band);
    return;
}
template void Density_solver<float>::init(const Density_solver<float>& density_solver);
template void Density_solver<double>::init(const Density_solver<double>& density_solver);
template void Density_solver<float>::init(const Density_solver<double>& density_solver);
template void Density_solver<double>::init(const Density_solver<float>& density_solver);

template<typename T>
void Density_solver<T>::destructor() {
    this->electron_density_init.destructor();
    this->magnetization_z.destructor();
    std::vector<Array_3D<T>>().swap(this->electron_densities);
    std::vector<Array_3D<T>>().swap(this->electron_densities_in);
    if (this->NLCC_flag) {
        this->electron_density_core.destructor();
    }
    this->eigen_solver.destructor();
    // this->effective_potential_nloc.destructor();
    this->domain_band_mpi_package.destructor();
    // this->exarr_mpi_package_with_band.destructor();
    return;
}

template<typename T>
void Density_solver<T>::show() const {
    int block_size = 20;
    int precision = 13;
    int width = 18;
    std::cout << std::right << std::setw(block_size) << "chemical_potential" << " = "
              << std::left << std::setprecision(precision) << std::setw(width) << std::fixed << this->chemical_potential << std::endl;
    std::cout << std::right << std::setw(block_size) << "electron_charge" << " = "
              << std::left << std::setprecision(precision) << std::setw(width) << std::fixed << this->electron_charge << std::endl;
    std::cout << std::right << std::setw(block_size) << "band_energy" << " = "
              << std::left << std::setprecision(precision) << std::setw(width) << std::fixed << this->band_energy << std::endl;
    std::cout << std::right << std::setw(block_size) << "entropy_energy" << " = "
              << std::left << std::setprecision(precision) << std::setw(width) << std::fixed << this->entropy_energy << std::endl;
    this->domain_vertices.show();
    this->domain_vertices_with_band.show();
    return;
}

template<typename T>
void Density_solver<T>::density_dump(const std::string& dir_name) const {
    bool if_has_directory_root = false;
    std::filesystem::path dir_root(dir_name);
    if (this->domain_vertices.get_comm_rank() == 0) {
        if (!std::filesystem::exists(dir_root)) {
            if (!std::filesystem::create_directories(dir_root)) {
                std::cerr << "Failed to create directory: " << dir_name << std::endl;
            } else {
                if_has_directory_root = true;
            }
        } else {
            if_has_directory_root = true;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &if_has_directory_root, 1, MPI_C_BOOL, MPI_LOR, this->domain_vertices.comm);
    if (!if_has_directory_root) return;
    uint comm_i = this->domain_vertices.get_active_comm_i();
    uint comm_j = this->domain_vertices.get_active_comm_j();
    uint comm_k = this->domain_vertices.get_active_comm_k();
    uint comm_b = this->domain_vertices.get_active_comm_b();
    char subdir_k[20];
    char subdir_j[20];
    char subdir_i[20];
    std::snprintf(subdir_k, sizeof(subdir_k), "comm_k_%d", comm_k);
    std::snprintf(subdir_j, sizeof(subdir_j), "comm_j_%d", comm_j);
    std::snprintf(subdir_i, sizeof(subdir_i), "comm_i_%d", comm_i);
    std::filesystem::path dir_k = dir_root / subdir_k;
    std::filesystem::path dir_j = dir_k / subdir_j;
    std::filesystem::path dir_i = dir_j / subdir_i;

    bool if_has_directory_k = false;
    if (comm_b == 0 && comm_i == 0 && comm_j == 0) {
        if (!std::filesystem::exists(dir_k)) {
            if (!std::filesystem::create_directories(dir_k)) {
                std::cerr << "Failed to create directory: " << dir_k << std::endl;
            } else {
                if_has_directory_k = true;
            }
        } else {
            if_has_directory_k = true;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &if_has_directory_k, 1, MPI_C_BOOL, MPI_LOR, this->domain_vertices.get_domain_3d_comm());
    if (!if_has_directory_k) return;

    bool if_has_directory_j = false;
    if (comm_b == 0 && comm_i == 0) {
        if (!std::filesystem::exists(dir_j)) {
            if (!std::filesystem::create_directories(dir_j)) {
                std::cerr << "Failed to create directory: " << dir_j << std::endl;
            } else {
                if_has_directory_j = true;
            }
        } else {
            if_has_directory_j = true;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &if_has_directory_j, 1, MPI_C_BOOL, MPI_LOR, this->domain_vertices.get_domain_3d_comm());
    if (!if_has_directory_j) return;

    bool if_has_directory_i = false;
    if (comm_b == 0) {
        if (!std::filesystem::exists(dir_i)) {
            if (!std::filesystem::create_directories(dir_i)) {
                std::cerr << "Failed to create directory: " << dir_i << std::endl;
            } else {
                if_has_directory_i = true;
            }
        } else {
            if_has_directory_i = true;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &if_has_directory_i, 1, MPI_C_BOOL, MPI_LOR, this->domain_vertices.get_domain_3d_comm());
    if (!if_has_directory_i) return;

    std::string dens_filename = dir_i / "density.bin";
    std::ofstream ofs(dens_filename, std::ios::binary);
    if (!ofs) {
        std::cerr << "open file failed\n";
    }
    ofs.write(
        reinterpret_cast<const char*>(this->electron_densities[0].data),
        this->electron_densities[0].length * sizeof(T)
    );
    ofs.close();
    MPI_Barrier(this->domain_vertices.get_domain_3d_comm());
    return;
}

template<typename T>
void Density_solver<T>::density_load(const std::string& dir_name){
    std::filesystem::path dir_root(dir_name);
    uint comm_i = this->domain_vertices.get_active_comm_i();
    uint comm_j = this->domain_vertices.get_active_comm_j();
    uint comm_k = this->domain_vertices.get_active_comm_k();
    uint comm_b = this->domain_vertices.get_active_comm_b();
    char subdir_k[20];
    char subdir_j[20];
    char subdir_i[20];
    std::snprintf(subdir_k, sizeof(subdir_k), "comm_k_%d", comm_k);
    std::snprintf(subdir_j, sizeof(subdir_j), "comm_j_%d", comm_j);
    std::snprintf(subdir_i, sizeof(subdir_i), "comm_i_%d", comm_i);
    std::filesystem::path dir_k = dir_root / subdir_k;
    std::filesystem::path dir_j = dir_k / subdir_j;
    std::filesystem::path dir_i = dir_j / subdir_i;

    bool if_has_directory_i = false;
    if (comm_b == 0) {
        if (!std::filesystem::exists(dir_i)) {
            if_has_directory_i = false;
        } else {
            if_has_directory_i = true;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &if_has_directory_i, 1, MPI_C_BOOL, MPI_LOR, this->domain_vertices.get_domain_3d_comm());
    assert(if_has_directory_i);
    if (!if_has_directory_i) return;

    std::string dens_filename = dir_i / "density.bin";
    std::ifstream ifs(dens_filename, std::ios::binary);
    if (!ifs) {
        std::cerr << "Error: cannot open file " << dens_filename << std::endl;
    }
    ifs.read(reinterpret_cast<char*>(this->electron_densities[0].data),
                this->electron_densities[0].length * sizeof(T));
    ifs.close();
    MPI_Barrier(this->domain_vertices.get_domain_3d_comm());
    return;
}

template class Density_solver<float>;
template class Density_solver<double>;
