        if (wl1_shadow.enable==1U && sample_gap<=period &&
            (sample_tick-feedback.wheel_sample_tick)<=pdMS_TO_TICKS(55U)) {
            observe_wl1(feedback.pitch_error,feedback.roll_angle,gyro,feedback.left_rpm,
                feedback.right_rpm,legs.left,legs.right,common_height,
                parameters.velocity_target,parameters.difference_target);
        }
