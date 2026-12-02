classdef GANCMO_V1Model
% Conditional WGAN-GP trained in complete shuffled endpoint epochs.
    methods(Static)
        function Model = train(Model,Data,D,S)
            % The caller checks archive change; this method enforces training eligibility.
            if numel(unique(Data.ref))<S.minimumDirections; return; end
            if isempty(Data.xF) || isempty(Data.xI) || ~all(isfinite([Data.xF;Data.xI]),'all'); return; end
            Previous = Model; initial = isempty(Model);
            if initial
                C = size(Data.cF,2)-1;
                Model = struct('lastData',[],'settings',S, ...
                    'avgG',[],'avgSqG',[],'avgC',[],'avgSqC',[],'iterG',0,'iterC',0);
                Model.netG = createGenerator(C,D,S);
                Model.netC = createCritic(D+C,S.criticHidden);
                epochs = S.initialEpochs;
            else
                epochs = S.updateEpochs;
            end
            % Advance the caller-owned training stream across events.
            % The outer stream scope restores the independent search stream.
            try
                Training = prepareTrainingArrays(Data);
                if ~initial
                    epochs = min(epochs,floor(S.maxContinuationGUpdates/Training.batchesPerEpoch));
                end
                assert(epochs>=1,'GANCMO_V1:EpochBudget','The budget must allow one complete epoch.');
                % Network topology stays fixed. Reuse parameter cells during this
                % event instead of traversing network layers at every Adam step.
                State = Model;
                State.netG = numericValues(Model.netG.Learnables);
                State.netC = numericValues(Model.netC.Learnables);
                for field = {'avgG','avgSqG','avgC','avgSqC'}
                    if ~isempty(State.(field{1}))
                        State.(field{1}) = numericValues(State.(field{1}));
                    end
                end
                % Both networks use the same fixed rate in every training event.
                rate = Model.settings.learningRate;
                for epoch = 1:epochs
                    batches = epochBatches(Training);
                    for batch = 1:Training.batchesPerEpoch
                        idx = batches{batch}; weights = Training.batchWeights{batch};
                        Real = Training.real(:,idx);
                        Cond = Training.conditions(:,idx);
                        for critic = 1:S.criticSteps
                            State = updateCritic(State,Real,Cond,weights,rate);
                        end
                        State = updateGenerator(State,Training,idx,Cond,weights,rate);
                    end
                end
                assertFinite(State.netG); assertFinite(State.netC);
                Model.netG.Learnables.Value = cellfun(@dlarray,State.netG,'UniformOutput',false);
                Model.netC.Learnables.Value = cellfun(@dlarray,State.netC,'UniformOutput',false);
                for field = {'avgG','avgSqG','avgC','avgSqC'}
                    if endsWith(field{1},'G'); values=Model.netG.Learnables;
                    else; values=Model.netC.Learnables; end
                    values.Value=cellfun(@dlarray,State.(field{1}),'UniformOutput',false);
                    Model.(field{1})=values;
                end
                Model.iterG=State.iterG; Model.iterC=State.iterC;
            catch err
                if strcmp(err.identifier,'GANCMO_V1:NonfiniteTraining')
                    Model = Previous; return;
                end
                rethrow(err);
            end
            % Keep the last successful training snapshot; failures roll back it too.
            Model.lastData = Data;
        end

        function Dec = sample(Model,Conditions,Problem,Noise)
            assert(size(Conditions,2)==Problem.M && all(isfinite(Conditions),'all'),'GANCMO_V1:BadQueryCondition', ...
                'Expected M reference-direction coordinates; no feasibility input.');
            if nargin<4
                Noise = Model.settings.noiseSigma*randn(size(Conditions,1),Problem.D);
            else
                assert(isequal(size(Noise),[size(Conditions,1),Problem.D]) && all(isfinite(Noise),'all'), ...
                    'GANCMO_V1:BadQueryNoise','Expected one finite D-dimensional noise row per condition.');
            end
            Conditions = encodeConditions(double(Conditions));
            generated = generatorForward(numericValues(Model.netG.Learnables),single(Noise'),single(Conditions'));
            normalized = (double(generated)'+1)/2;
            normalized = min(1,max(0,normalized));
            Dec = double(Problem.lower)+normalized.*(double(Problem.upper)-double(Problem.lower));
        end

        function Scores = score(Model,Dec,Conditions,Problem)
        % Conditional critic ranking only: no oracle calls, training or RNG.
            assert(size(Dec,2)==Problem.D && size(Conditions,2)==Problem.M && ...
                size(Dec,1)==size(Conditions,1) && all(isfinite(Dec),'all'), ...
                'GANCMO_V1:BadScoreInput','Expected finite decisions and matching conditions.');
            Conditions = encodeConditions(double(Conditions));
            if isempty(Dec); Scores = zeros(0,1); return; end
            span = double(Problem.upper)-double(Problem.lower); span(span<=eps) = 1;
            normalized = (double(Dec)-double(Problem.lower))./span;
            input = single([2*normalized-1,Conditions]');
            V=numericValues(Model.netC.Learnables);
            hidden=V{1}*input+V{2};
            Scores = double(V{3}*max(hidden*.2,hidden)+V{4})';
        end
    end
end

function assertFinite(values)
    for k = 1:numel(values)
        if ~all(isfinite(values{k}),'all')
            error('GANCMO_V1:NonfiniteTraining','Nonfinite network gradients or parameters.');
        end
    end
end

function values = numericValues(learnables)
    values=cellfun(@extractdata,learnables.Value,'UniformOutput',false);
end

function Model = updateCritic(Model,Real,Cond,weights,rate)
    n=size(Real,2);
    Z=single(Model.settings.noiseSigma*randn(size(Real,1),n));
    fake = generatorForward(Model.netG,Z,Cond);
    epsilon=rand(1,n,'single'); hat=epsilon.*Real+(1-epsilon).*fake;
    gradients=criticGradients(Model.netC,Real,Cond,fake,hat,weights,single(10));
    assertFinite(gradients); Model.iterC=Model.iterC+1;
    [Model.netC,Model.avgC,Model.avgSqC]=adamStep(Model.netC,gradients, ...
        Model.avgC,Model.avgSqC,Model.iterC,rate);
end

function Model = updateGenerator(Model,T,idx,Cond,weights,rate)
    Z=single(Model.settings.noiseSigma*randn(size(T.real,1),numel(idx)));
    gradients=generatorGradients(Model.netG,Model.netC,Cond,Z,T,idx,weights,Model.settings.endpointWeight);
    assertFinite(gradients); Model.iterG=Model.iterG+1;
    [Model.netG,Model.avgG,Model.avgSqG]=adamStep(Model.netG,gradients, ...
        Model.avgG,Model.avgSqG,Model.iterG,rate);
end

function [params,avg,avgSq] = adamStep(params,gradients,avg,avgSq,iteration,rate)
% R2025b bias correction multiplies the rate; epsilon is outside the square root.
    if isempty(avg)
        avg=repmat({single(0)},size(params)); avgSq=avg;
    end
    step=single(rate*sqrt(1-.9^iteration));
    for k=1:numel(params)
        grad=gradients{k};
        avg{k}=single(0).*avg{k}+grad;
        avgSq{k}=single(.9).*avgSq{k}+single(.1).*grad.*grad;
        params{k}=params{k}-step.*(avg{k}./(sqrt(avgSq{k})+single(1e-8)));
    end
end

function T = prepareTrainingArrays(Data)
%PREPARETRAININGARRAYS Sharing an infeasible endpoint never duplicates its mass.
    X = [Data.xF;Data.xI]; Meta = [Data.cF;Data.cI];
    % Full archive metadata controls the unchanged endpoint schedule only.
    assert(all(isfinite(Meta),'all') && all(ismember(Meta(:,end),[0 1])), ...
        'GANCMO_V1:BadCondition','Expected valid archive direction/side metadata.');
    direction = Meta(:,1:end-1);
    Meta(:,1:end-1) = direction./max(vecnorm(direction,2,2),eps);
    [~,keep] = unique([X,Meta(:,end)],'rows','stable'); X = X(keep,:); Meta = Meta(keep,:);
    [~,~,scheduleGroups] = unique(Meta,'rows');
    % Both networks and endpoint matching receive only the retained condition.
    C = Meta(:,1:end-1);
    [~,~,groups] = unique(C,'rows');
    T = struct('real',single(2*X'-1),'conditions',single(C'),'groups',groups);
    % Membership is fixed throughout this training event. Cache it once;
    % retain the original sorted group/row order and every RNG call below.
    T.realDouble = double(T.real);
    sideGroups = {unique(scheduleGroups(Meta(:,end)==0)),unique(scheduleGroups(Meta(:,end)==1))};
    T.groupSize = accumarray(groups,1);
    T.poolRows = zeros(max(T.groupSize),numel(T.groupSize));
    for group = 1:numel(T.groupSize)
        rows = find(groups==group);
        T.poolRows(:,group) = rows(end);
        T.poolRows(1:numel(rows),group) = rows;
    end
    T.sideRows={find(Meta(:,end)==1)',find(Meta(:,end)==0)'};
    countF=numel(T.sideRows{1}); countI=numel(T.sideRows{2});
    nominal=2*max(cellfun(@numel,sideGroups));
    T.batchesPerEpoch=min(ceil((countF+countI)/nominal),min(countF,countI));
    K=T.batchesPerEpoch;
    T.cutsF=floor((0:K)*countF/K); T.cutsI=floor((0:K)*countI/K);
    T.batchWeights=cell(1,K);
    for k=1:K
        nF=T.cutsF(k+1)-T.cutsF(k); nI=T.cutsI(k+1)-T.cutsI(k);
        T.batchWeights{k}=single([repmat((nF+nI)/(2*nF),1,nF),repmat((nF+nI)/(2*nI),1,nI)]);
    end
end

function C = encodeConditions(C)
% Only M unit-reference coordinates enter either network.
    assert(all(isfinite(C),'all'), ...
        'GANCMO_V1:BadCondition','Invalid reduced condition.');
    C = C./max(vecnorm(C,2,2),eps);
end

function batches = epochBatches(T)
% Every unique endpoint is scheduled once, including both tail slices.
    orderF=T.sideRows{1}(randperm(numel(T.sideRows{1})));
    orderI=T.sideRows{2}(randperm(numel(T.sideRows{2})));
    batches=cell(1,T.batchesPerEpoch);
    for k=1:T.batchesPerEpoch
        batches{k}=[orderF(T.cutsF(k)+1:T.cutsF(k+1)),orderI(T.cutsI(k)+1:T.cutsI(k+1))];
    end
end

function gradients = criticGradients(netC,real,cond,fake,hat,weights,gpLambda)
% The same affine layer evaluates real, generated and interpolated batches.
    W1=netC{1}; W2=netC{3}; D=size(fake,1); n=size(fake,2);
    realX=[real;cond]; fakeX=[fake;cond]; hatX=[hat;cond];
    pre=W1*[realX,fakeX,hatX]+netC{2};
    realPre=pre(:,1:n); fakePre=pre(:,n+1:2*n); hatPre=pre(:,2*n+1:end);
    realSlope=leakySlope(realPre); fakeSlope=leakySlope(fakePre); hatSlope=leakySlope(hatPre);
    realHidden=max(realPre*.2,realPre); fakeHidden=max(fakePre*.2,fakePre);
    mass=weights.*single(1/numel(weights));
    % The input-gradient penalty has zero derivative through the piecewise-constant mask.
    first=W1(:,1:D); S=W2'.*hatSlope;
    g=first'*S; r=sqrt(sum(g.^2,1)+single(1e-12));
    U=g.*((2*gpLambda*mass).*(r-1)./r);
    % Wasserstein derivatives from the real and fake forwards. Output bias cancels.
    realAdj=(W2'.*mass).*realSlope; fakeAdj=(W2'.*mass).*fakeSlope;
    dW1=fakeAdj*fakeX'-realAdj*realX';
    dW1(:,1:D)=dW1(:,1:D)+S*U';
    dW2=mass*fakeHidden'-mass*realHidden'+sum((first*U).*hatSlope,2)';
    gradients={dW1;sum(fakeAdj,2)-sum(realAdj,2);dW2;single(0)};
end

function mask = leakySlope(x)
% MATLAB R2025b leakyrelu uses the negative-branch slope at zero.
    mask=ones(size(x),'single');
    mask(x<=0)=single(.2);
end

function gradients = generatorGradients(netG,netC,C,Z,T,idx,weights,endpointWeight)
    input=[Z;C]; pre=netG{1}*input+netG{2}; hidden=sin(pre);
    output=netG{3}*hidden+netG{4};
    criticPre=netC{1}*[output;C]+netC{2};
    nearest=nearestRows(T,idx,output);
    target=T.real(:,nearest);
    residual=output-target; D=size(output,1);
    distance=sqrt(mean(residual.^2,1)+single(1e-8));
    mass=weights.*single(1/numel(weights));
    % Generator derivatives of the weighted negative critic score and endpoint RMS.
    criticAdj=(netC{3}'.*(-mass)).*leakySlope(criticPre);
    outputAdj=netC{1}(:,1:D)'*criticAdj+residual.*((single(endpointWeight)*mass)./(single(D)*distance));
    hiddenAdj=(netG{3}'*outputAdj).*cos(pre);
    gradients={hiddenAdj*input';sum(hiddenAdj,2);outputAdj*hidden';sum(outputAdj,2)};
end

function nearest = nearestRows(T,idx,output)
% The last endpoint pads shorter groups; a distance tie retains the first row.
    nearest=reshape(idx,1,[]);
    groups=T.groups(idx); sizes=T.groupSize(groups);
    columns=find(sizes>1);
    if isempty(columns); return; end
    width=max(sizes(columns)); D=size(T.real,1);
    rows=T.poolRows(1:width,groups(columns));
    endpoints=reshape(T.realDouble(:,rows),D,width,[]);
    query=reshape(double(output(:,columns)),D,1,[]);
    distance=reshape(sqrt(sum((endpoints-query).^2,1)),width,[]);
    [~,local]=min(distance,[],1);
    nearest(columns)=rows(local+(0:numel(columns)-1)*width);
end

function output = generatorForward(V,Z,C)
    output=V{3}*sin(V{1}*[Z;C]+V{2})+V{4};
end

function netG = createGenerator(C,D,S)
% One joint input [D-dimensional noise; M-dimensional direction].
    inputDim=D+C;
    layer=fullyConnectedLayer(S.generatorHidden,'Name','pair_guide_g_fc1');
    % Retain condition initialization scales; noise columns use Glorot bounds.
    limit=single(sqrt(6/(inputDim+S.generatorHidden)));
    weights=zeros(S.generatorHidden,inputDim,'single');
    weights(:,1:D)=limit*(2*rand(S.generatorHidden,D,'single')-1);
    weights(:,D+1:end)=S.referenceWeightScale*randn(S.generatorHidden,C,'single');
    layer.Weights=weights;
    layers=[featureInputLayer(inputDim,'Normalization','none','Name','pair_guide_g_in'); ...
        layer;functionLayer(@sin,'Formattable',true,'Name','pair_guide_g_sine1'); ...
        fullyConnectedLayer(D,'Name','pair_guide_g_out')];
    netG=dlnetwork(layerGraph(layers));
end

function netC = createCritic(inputDim,hidden)
% Conditional endpoint critic; its scalar output is unrestricted.
    layers=[featureInputLayer(inputDim,'Normalization','none','Name','pair_guide_c_in'); ...
        fullyConnectedLayer(hidden,'Name','pair_guide_c_fc1'); ...
        leakyReluLayer(.2,'Name','pair_guide_c_lrelu1'); ...
        fullyConnectedLayer(1,'Name','pair_guide_c_out')];
    netC=dlnetwork(layerGraph(layers));
end
