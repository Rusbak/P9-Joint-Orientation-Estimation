function [receivedLeft, receivedRight] = generate_free_field_signal( ...
    listener, talker, command, cfg)

    % Indexes for the current angles
    listenerMeasurementIdx = listener.currentMeasurementIdx;
    talkerMeasurementIdx = talker.currentMeasurementIdx;

    % Retrieve impulse responses
    hrirLeft = double(listener.HRIRs( ...
        :, 1, listenerMeasurementIdx));
    hrirRight = double(listener.HRIRs( ...
        :, 2, listenerMeasurementIdx));

    talkerIr = double(talker.impulseResponses( ...
        talkerMeasurementIdx, :));

    % Positioning of talker mouth and listener ears
    mouthPosition = talker.mouthPosition;
    leftEarPosition = listener.leftEarPosition;
    rightEarPosition = listener.rightEarPosition;

    % Distance from talker mouth to listener ears
    distanceLeft = norm(leftEarPosition - mouthPosition);
    distanceRight = norm(rightEarPosition - mouthPosition);

    % Propagation delay between talker and listener
    delayLeft = distanceLeft / cfg.soundSpeed;
    delayRight = distanceRight / cfg.soundSpeed;
    minDelay = min(delayLeft, delayRight);

    % Original command signal
    signal = command.signal;

    % Signal emitted from the talker
    emittedSignal = conv(signal, talkerIr, 'full');

    % Samples and timesteps of the emitted signal
    numEmittedSamples = length(emittedSignal);
    emittedTimeSteps = (0:numEmittedSamples-1)' / cfg.fs;

    % Fractional-delay propagation.
    % Interpolation avoids restricting delays to whole samples.
    propagatedLeft = interp1( ...
        emittedTimeSteps, emittedSignal, ...
        emittedTimeSteps - delayLeft, 'linear', 0);
    propagatedRight = interp1( ...
        emittedTimeSteps, emittedSignal, ...
        emittedTimeSteps - delayRight, 'linear', 0);

    % Free-field spherical spreading.
    receivedLeft = propagatedLeft / distanceLeft;
    receivedRight = propagatedRight / distanceRight;

    % Receive the binaural signal
    receivedLeft = conv(receivedLeft, hrirLeft, 'full');
    receivedRight = conv(receivedRight, hrirRight, 'full');

    % Time steps of received signals
    receivedTimeStepsLeft = ...
        (0:length(receivedLeft)-1)' / cfg.fs + delayLeft;
    
    receivedTimeStepsRight = ...
        (0:length(receivedRight)-1)' / cfg.fs + delayRight;

    % testing the signals
    figure;
    
    subplot(3,1,1);
    plot(emittedTimeSteps, emittedSignal);
    xlabel("Time (s)");
    ylabel("Amplitude");
    title("Emitted Signal");
    grid on;

    subplot(3,1,2);
    plot(receivedTimeStepsLeft, receivedLeft);
    xlabel("Time (s)");
    ylabel("Amplitude");
    title("Left Signal");
    grid on;
    
    subplot(3,1,3);
    plot(receivedTimeStepsRight, receivedRight);
    xlabel("Time (s)");
    ylabel("Amplitude");
    title("Right Signal");
    grid on;


    disp(chocolate.cookie) % just to trigger a crash

    % Note: I was originally planning one doing 1 second after earliest
    % arrival(minDelay), but then we would lose information about the
    % distance between talker mouth and listener ear
end
