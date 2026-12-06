function [orientations, positions] = calculate_ori_and_pos( ...
    listener, talker, cfg)
    
    % current measurement angles
    listenerAngle = listener.angleDegs(listener.currentAngleIdx);
    talkerAngle = talker.angleDegs(talker.currentAngleIdx);

    % Absolute orientations
    listenerOriAbsDeg = cfg.listenerBearing - listenerAngle;
    talkerOriAbsDeg = cfg.talkerBearing - talkerAngle;

    % Positioning of talker mouth and listener ears based on absolute
    % orientation
    positions = struct();

    % Mouth
    talkerPosition = cfg.talkerPosition(1:2);
    mouthOffset = talker.mouthOffset(1:2);

    talkerOrientation = deg2rad(talkerOriAbsDeg);
    mouthRotationMatrix = [cos(talkerOrientation), -sin(talkerOrientation); ...
                            sin(talkerOrientation),  cos(talkerOrientation)];

    positions.mouth = talkerPosition(:) + ...
                        mouthRotationMatrix * mouthOffset;

    % Ears
    listenerPosition = cfg.listenerPosition(1:2);
    earOffsets = squeeze(listener.earSpacing(1, 1:2, :));

    listenerOrientation = deg2rad(listenerOriAbsDeg);
    earRotationMatrix = [cos(listenerOrientation), -sin(listenerOrientation); ...
                         sin(listenerOrientation),  cos(listenerOrientation)];

    positions.leftEar = listenerPosition(:) + ...
                        earRotationMatrix * earOffsets(:, 2);
    positions.rightEar = listenerPosition(:) + ...
                        earRotationMatrix * earOffsets(:, 1);

    % Relative orientations
    listenerToMouth = positions.mouth - listenerPosition(:);
    listenerBearingToMouth = atan2d(listenerToMouth(2), ...
                                    listenerToMouth(1));

    listenerOriRelDeg = listenerBearingToMouth - listenerOriAbsDeg;
    
    talkerOriRelDeg = talkerAngle;

    % Wrap all orientations to [-180, 180)
    orientations = struct();

    % Absolute
    orientations.listenerOriAbsDeg = mod(listenerOriAbsDeg + 180, 360) - 180;
    orientations.talkerOriAbsDeg = mod(talkerOriAbsDeg + 180, 360) - 180;
    
    % Relative
    orientations.listenerOriRelDeg = mod(listenerOriRelDeg + 180, 360) - 180;
    orientations.talkerOriRelDeg = mod(talkerOriRelDeg + 180, 360) - 180;

    disp('-=- Testing Orientation -=-')
    disp('Listener:')
    fprintf('\tBearing: %.3f', cfg.listenerBearing)
    fprintf('\n\tSelected angle: %.3f', listenerAngle)
    fprintf('\n\tAbsolute Ori: %.3f', orientations.listenerOriAbsDeg)
    fprintf('\n\tRelative Ori: %.3f', orientations.listenerOriRelDeg)
    fprintf('\n\tLeft Ear Pos: [%.3f, %.3f]', ...
        positions.leftEar(1), positions.leftEar(2));
    fprintf('\n\tRight Ear Pos: [%.3f, %.3f]\n', ...
        positions.rightEar(1), positions.rightEar(2));

    disp('Talker:')
    fprintf('\tBearing: %.3f', cfg.talkerBearing)
    fprintf('\n\tSelected angle: %.3f', talkerAngle)
    fprintf('\n\tAbsolute Ori: %.3f', orientations.talkerOriAbsDeg)
    fprintf('\n\tRelative Ori: %.3f', orientations.talkerOriRelDeg)
    fprintf('\n\tMouth Pos: [%.3f, %.3f]\n', ...
        positions.mouth(1), positions.mouth(2));
end