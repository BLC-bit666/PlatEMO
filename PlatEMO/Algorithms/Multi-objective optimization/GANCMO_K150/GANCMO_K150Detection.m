function [State,triggered,delta,threshold] = GANCMO_K150Detection(State,Data,Previous,referenceCount)
% Formula-2 change from the last successful training; initialized threshold never rises.
% Learn the distance scale from local archive motion, without a D-based clock.
    triggered = false; delta = NaN; threshold = NaN;
    if ~isempty(State); threshold = State.theta; end
    if ~validPoints(Data) || ~validPoints(Previous); return; end
    current = (Data.xF+Data.xI)/2;
    previous = (Previous.xF+Previous.xI)/2;
    delta = nearestMotion(current,previous);
    if ~isfinite(delta); return; end
    if isempty(State)
        State = initialize(Previous,referenceCount);
        if isempty(State); State = initialize(Data,referenceCount); end
        if isempty(State)
            % No spatial scale from a singleton. Allow meaningful movement
            % to retrain, without storing a zero threshold in the running minimum.
            triggered = abs(delta)>1e-12;
            return;
        end
    end
    motion = nearestMotion(current,State.previous);
    State.previous = current;
    % Zero scores are observed; zero local motion does not lower the scale.
    if isfinite(motion) && motion>0
        State.samples = State.samples+1;
        resolution = spacing(current);
        if isfinite(resolution)
            candidate = max(sqrt(resolution*motion),sqrt(State.referenceCount)*motion);
            State.smoothed = State.smoothed+(candidate-State.smoothed)/sqrt(State.samples);
            State.theta = min(State.theta,State.smoothed);
        end
    end
    threshold = State.theta;
    triggered = abs(delta)>threshold;
end

function motion = nearestMotion(current,previous)
    if isequal(current,previous) && all(isfinite(current),'all')
        motion=0;
    else
        motion=mean(sqrt(min(pdist2(current,previous,'squaredeuclidean'),[],2)));
    end
end

function State = initialize(Data,referenceCount)
    State = [];
    points = (Data.xF+Data.xI)/2;
    [radius,count] = spacing(points);
    if ~isfinite(radius) || radius<=0; return; end
    assert(referenceCount>=numel(unique(Data.ref)) && referenceCount==floor(referenceCount));
    theta = sqrt(referenceCount)*radius;
    State = struct('theta',theta,'samples',count,'previous',points, ...
        'smoothed',theta,'referenceCount',referenceCount);
end

function [radius,count] = spacing(points)
% RMS nearest distinct neighbor distance, not distance from the centroid.
    points = unique(points,'rows'); count = size(points,1); radius = NaN;
    if count<2; return; end
    distances = pdist2(points,points,'squaredeuclidean'); distances(1:count+1:end) = Inf;
    % Retain the original sqrt-then-square rounding of each nearest distance.
    radius = sqrt(mean(sqrt(min(distances,[],2)).^2));
end

function valid = validPoints(Data)
    valid = ~isempty(Data.xF) && ~isempty(Data.xI) && ...
        all(isfinite([Data.xF;Data.xI]),'all');
end
