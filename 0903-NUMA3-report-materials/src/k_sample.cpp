
#include "k_sample.h"

K_sample::K_sample(const K_sample_control& k_sample_control,
                    const Geometry& geometry)
                : k_sample_control(k_sample_control),geometry(geometry) {}

K_sample::K_sample(const K_sample& other) 
                : k_sample_control(other.k_sample_control), geometry(other.geometry) {
    *this = other;
}

K_sample::~K_sample() {}

K_sample& K_sample::operator=(const K_sample& other) {
    this->G1[0] = other.G1[0];
    this->G1[1] = other.G1[1];
    this->G1[2] = other.G1[2];

    this->G2[0] = other.G2[0];
    this->G2[1] = other.G2[1];
    this->G2[2] = other.G2[2];

    this->G3[0] = other.G3[0];
    this->G3[1] = other.G3[1];
    this->G3[2] = other.G3[2];

    this->nkpt = other.nkpt;

    this->k_weights.deepcopy(std::move(other.k_weights.as_type(this->k_weights.data)));
    this->relative_k1s.deepcopy(std::move(other.relative_k1s.as_type(this->relative_k1s.data)));
    this->relative_k2s.deepcopy(std::move(other.relative_k2s.as_type(this->relative_k2s.data)));
    this->relative_k3s.deepcopy(std::move(other.relative_k3s.as_type(this->relative_k3s.data)));

    return *this;
}

K_sample& K_sample::operator=(K_sample&& other) {
    this->G1[0] = other.G1[0];
    this->G1[1] = other.G1[1];
    this->G1[2] = other.G1[2];

    this->G2[0] = other.G2[0];
    this->G2[1] = other.G2[1];
    this->G2[2] = other.G2[2];

    this->G3[0] = other.G3[0];
    this->G3[1] = other.G3[1];
    this->G3[2] = other.G3[2];

    this->nkpt = other.nkpt;

    this->k_weights.deepcopy(std::move(other.k_weights));
    this->relative_k1s.deepcopy(std::move(other.relative_k1s));
    this->relative_k2s.deepcopy(std::move(other.relative_k2s));
    this->relative_k3s.deepcopy(std::move(other.relative_k3s));
    return *this;
}

/**
 * @brief   Calculate cross product of two vectors in R^3
 *         
 * @ref https://github.com/SPARC-X/SPARC/blob/deee67b46f3a468910e415d45fcdddd1543cc8c4/src/initialization.c#L62
 */
void Cross_Product(
    double* x,double* y,double* z,
    double a1,double a2,double a3,
    double b1,double b2,double b3)
{
    *x = a2*b3-a3*b2;
    *y = a3*b1-a1*b3;
    *z = a1*b2-a2*b1;
}
/**
 * @brief Calculate reciprocal lattice vectors
 * 
 * @ref https://github.com/SPARC-X/SPARC/blob/deee67b46f3a468910e415d45fcdddd1543cc8c4/src/initialization.c#L76
 */
void K_sample::cal_Gs() {
    double a1_x = this->geometry.v1[0];
    double a1_y = this->geometry.v1[1];
    double a1_z = this->geometry.v1[2];
    double a2_x = this->geometry.v2[0];
    double a2_y = this->geometry.v2[1];
    double a2_z = this->geometry.v2[2];
    double a3_x = this->geometry.v3[0];
    double a3_y = this->geometry.v3[1];
    double a3_z = this->geometry.v3[2];
    double volume = 0.0;
    double crossx,crossy,crossz;
    Cross_Product(&crossx,&crossy,&crossz,a2_x,a2_y,a2_z,a3_x,a3_y,a3_z);
    volume = crossx*a1_x + crossy*a1_y + crossz*a1_z;

    //Calculate G1
    Cross_Product(&crossx,&crossy,&crossz,a2_x,a2_y,a2_z,a3_x,a3_y,a3_z);
    this->G1[0] = 2.0*M_PI*crossx/(volume);
    this->G1[1] = 2.0*M_PI*crossy/(volume);
    this->G1[2] = 2.0*M_PI*crossz/(volume);
    //Calculate G2
    Cross_Product(&crossx,&crossy,&crossz,a3_x,a3_y,a3_z,a1_x,a1_y,a1_z);
    this->G2[0] = 2.0*M_PI*crossx/(volume);
    this->G2[1] = 2.0*M_PI*crossy/(volume);
    this->G2[2] = 2.0*M_PI*crossz/(volume);
    //Calculate G3
    Cross_Product(&crossx,&crossy,&crossz,a1_x,a1_y,a1_z,a2_x,a2_y,a2_z);
    this->G3[0] = 2.0*M_PI*crossx/(volume);
    this->G3[1] = 2.0*M_PI*crossy/(volume);
    this->G3[2] = 2.0*M_PI*crossz/(volume);
    return;
}

void K_sample::generate_kpoints() {
    if (this->k_sample_control.method == 0) {
        this->nkpt = this->k_sample_control.nkpts[0]
                   * this->k_sample_control.nkpts[1]
                   * this->k_sample_control.nkpts[2];
        this->k_weights.reconstructor(this->nkpt);
        this->relative_k1s.reconstructor(this->nkpt);
        this->relative_k2s.reconstructor(this->nkpt);
        this->relative_k3s.reconstructor(this->nkpt);
        double step1 = 1.0/(double)this->k_sample_control.nkpts[0];
        double step2 = 1.0/(double)this->k_sample_control.nkpts[1];
        double step3 = 1.0/(double)this->k_sample_control.nkpts[2];
        double shift1 = step1 * this->k_sample_control.k_shifts[0];
        double shift2 = step2 * this->k_sample_control.k_shifts[1];
        double shift3 = step3 * this->k_sample_control.k_shifts[2];
        int count = 0;
        double weight = 1.0/(double)this->nkpt;
        for (int k = 0; k < this->k_sample_control.nkpts[2]; k++)
        {
            for (int j = 0; j < this->k_sample_control.nkpts[1]; j++)
            {
                for (int i = 0; i < this->k_sample_control.nkpts[0]; i++)
                {
                    this->k_weights[count] = weight;
                    this->relative_k1s[count] = i * step1 + shift1;
                    this->relative_k2s[count] = j * step2 + shift2;
                    this->relative_k3s[count] = k * step3 + shift3;
                    count++;
                }
            }
        }
    } else {
        assert(this->k_sample_control.method == 0);
    }
    return;
}

void K_sample::init() {
    this->cal_Gs();
    this->generate_kpoints();
    return;
}

void K_sample::show() const {
    std::cout << "nkpt = " << this->nkpt << std::endl;
    std::cout << "G1 = [" << std::setw(14) << std::setprecision(8) << std::fixed << this->G1[0] << ", "
        << std::setw(14) << std::setprecision(8) << std::fixed << this->G1[1] << ", " 
        << std::setw(14) << std::setprecision(8) << std::fixed << this->G1[2] << "]" << std::endl;
    std::cout << "G2 = [" << std::setw(14) << std::setprecision(8) << std::fixed << this->G2[0] << ", "
        << std::setw(14) << std::setprecision(8) << std::fixed << this->G2[1] << ", " 
        << std::setw(14) << std::setprecision(8) << std::fixed << this->G2[2] << "]" << std::endl;
    std::cout << "G3 = [" << std::setw(14) << std::setprecision(8) << std::fixed << this->G3[0] << ", "
        << std::setw(14) << std::setprecision(8) << std::fixed << this->G3[1] << ", " 
        << std::setw(14) << std::setprecision(8) << std::fixed << this->G3[2] << "]" << std::endl;
    for (int ikpt = 0; ikpt < this->nkpt; ++ikpt)
    {
        std::cout << std::setw(14) << std::setprecision(8) << std::fixed 
        << "k[" << ikpt << "] = [" 
        << this->relative_k1s[ikpt] <<", "
        << this->relative_k2s[ikpt] <<", "
        << this->relative_k3s[ikpt] <<"], "
        << "weight = " << this->k_weights[ikpt]
        << std::endl;
    }
}


