#include "atomic_solver.h"

template<typename T>
Atomic_solver<T>::Atomic_solver(const Psp8_file& psp8_file)
                : psp8_file(psp8_file) {}

template<typename T>
Atomic_solver<T>::~Atomic_solver() {}

template<typename T>
void Atomic_solver<T>::print_atom_info(std::ostream& output) {
    output << "zatom = " << this->psp8_file.zatom << std::endl;
}


template class Atomic_solver<float>;
template class Atomic_solver<double>;
