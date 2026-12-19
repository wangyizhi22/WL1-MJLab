#pragma once
#include <cmath>
#include "infer.h"
#include "CtrlAlgorithm/LegKinematics.hpp"
// Bench diagnostics only. This code has no access to motor/servo outputs.
struct ShadowLog {
    uint32_t enable, sequence, valid;
    float x[12], prediction[4];
};
extern "C" { volatile ShadowLog wl1_shadow = {}; }
static inline void observe_wl1(float pitch_deg,float roll_deg,const double *gyro,
    float left_rpm,float right_rpm,float left_mm,float right_mm,float common_mm,
    float desired_rpm,float desired_delta) {
    constexpr float rad=0.01745329252f;
    constexpr float rpm_to_mps=0.022f*6.283185307f/60.f;
    auto joint=[](float mm) {return LegKinematics::getMotorAngleForHeight(mm)*0.01745329252f-0.56992815f;};
    float h=0.5f*(joint(left_mm)+joint(right_mm));
    // Approximations for observation only. Signs and offsets require bench calibration.
    float x[12]={10.f*rad*pitch_deg,float(gyro[1])*.5f,(left_rpm+right_rpm)*rpm_to_mps,
        float(gyro[2])*.5f,10.f*rad*roll_deg,h*2.f,h*h*5.f,
        2.f*desired_rpm*rpm_to_mps,-.5f*desired_delta*rpm_to_mps/.144f,
        2.f*joint(common_mm),float(gyro[0])*.5f,0.f};
    float y[4]={};
    int valid=wl1_infer(x,y);
    for(int j=0;j<12;j++) wl1_shadow.x[j]=x[j];
    for(int j=0;j<4;j++) wl1_shadow.prediction[j]=y[j];
    wl1_shadow.valid=valid;
    wl1_shadow.sequence=wl1_shadow.sequence+1u;
}
