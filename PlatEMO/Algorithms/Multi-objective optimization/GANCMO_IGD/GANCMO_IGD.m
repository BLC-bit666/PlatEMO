classdef GANCMO_IGD < ALGORITHM
% <2026> <multi> <real> <constrained>
% type --- 1 --- Type of operator (1. GA 2. DE)
% Archive-screened CGAN candidates with progress-based variation mixing.
% References: Tian et al., IEEE TEVC 25(1):102-116, 2021;
% Gulrajani et al., Improved Training of Wasserstein GANs, NeurIPS 2017.
% Copyright (c) 2026 BIMK Group. PlatEMO research-use and citation terms apply.
    properties(SetAccess=private)
        Settings = GANCMO_IGDSettings();
    end
    methods
        function Algorithm = GANCMO_IGD(varargin)
            Algorithm@ALGORITHM(varargin{:});
        end

        function main(Algorithm,Problem)
            type = Algorithm.ParameterSet(1);
            assert(isnumeric(type) && isscalar(type) && isreal(type) && ismember(type,[1 2]), ...
                'GANCMO_IGD:BadOperatorType','type must be 1 (GA) or 2 (DE).');
            utility = fullfile(fileparts(which('ALGORITHM')),'Utility functions');
            addpath(utility,'-begin');
            for name = {'TournamentSelection','OperatorGA','OperatorDE'}
                assert(strcmp(which(name{1}),fullfile(utility,[name{1},'.m'])), ...
                    'GANCMO_IGD:ShadowedOperator','Expected the native Utility functions implementation of %s.',name{1});
            end
            [W,~] = UniformPoint(max(2,round(Problem.N)),Problem.M);
            Algorithm.Settings = GANCMO_IGDSettings(size(W,1));
            S = Algorithm.Settings;
            state = rng; data = state.State;
            if iscell(data); data = data{1}; end
            seed = mod(sum(double(data(1:min(16,numel(data))))),2^32-1);
            trainStream = RandStream('mt19937ar','Seed',mod(seed+104729,2^32-1));
            queryStream = RandStream('mt19937ar','Seed',mod(seed+130363,2^32-1));
            P1 = Problem.Initialization(min(Problem.N,Problem.maxFE-Problem.FE));
            P2 = P1([]);
            if Problem.FE<Problem.maxFE
                P2 = Problem.Initialization(min(Problem.N,Problem.maxFE-Problem.FE));
            end
            initialFE = Problem.FE;
            F1 = GANCMO_IGDFitness(P1.objs,P1.cons); F2 = [];
            if ~isempty(P2); F2 = GANCMO_IGDFitness(P2.objs); end
            Scale = struct('minimum',min([P1.objs;P2.objs],[],1), ...
                'span',ones(1,Problem.M));
            [Archive,Scale,Guide] = GANCMO_IGDArchive.update([], ...
                [P1,P2],W,Problem,Scale);
            Model = []; generation = 0; batch = Problem.N;
            Detection = []; useCGAN = false;
            stepFE = 50*Problem.N;
            nextRecordFE = stepFE;
            Algorithm.metric.IGD_history = zeros(0,3);
            while true
                % NotTerminated saves this P1 and throws on the final evaluation.
                if Problem.FE>=nextRecordFE
                    Algorithm.metric.IGD_history(end+1,:) = [generation,Problem.FE,Problem.CalMetric('IGD',P1)];
                    nextRecordFE = nextRecordFE+stepFE;
                end
                if ~Algorithm.NotTerminated(P1); break; end
                generation = generation+1; beforeFE = Problem.FE;
                budget = min(batch,max(0,Problem.maxFE-beforeFE));
                n1 = min(Problem.N,ceil(budget/2)); n2 = min(Problem.N,floor(budget/2));
                [~,quota] = GANCMO_IGDControl(beforeFE,initialFE,Problem.maxFE,n1);
                Data = GANCMO_IGDArchive.endpoints(Archive,size(W,1),Problem);
                GuideData = struct('ref',Data.ref(Guide));
                q = zeros(0,Problem.D);
                due = isempty(Model);
                if ~due
                    [Detection,due] = GANCMO_IGDDetection(Detection,Data,Model.lastData,size(W,1));
                end
                if due
                    useCGAN = false; beforeG = 0;
                    if ~isempty(Model); beforeG = Model.iterG; end
                    if quota>0
                        Data = GANCMO_IGDArchive.training(Archive,W,Scale,Problem);
                        scope = streamScope(trainStream); %#ok<NASGU>
                        Model = GANCMO_IGDModel.train(Model,Data,Problem.D,S);
                        clear scope;
                        useCGAN = ~isempty(Model) && Model.iterG>beforeG;
                    end
                end
                if quota>0 && ~isempty(Model)
                    scope = streamScope(queryStream); %#ok<NASGU>
                    q = GANCMO_IGDCandidates(Model,Archive,W,P1,P2,Problem,quota,S,GuideData,useCGAN);
                    clear scope;
                end
                [O1,O2,Generated] = GANCMO_IGDOffspring(Problem,P1,P2,F1,F2,n1,n2,q,seed,generation,type);
                assert(Problem.FE-beforeFE==budget && Problem.FE<=Problem.maxFE, ...
                    'GANCMO_IGD:EvaluationBudget','Incorrect true evaluation count.');
                % Batch minimum equals updating the historical ideal point
                % after every evaluated child, including infeasible/rejected ones.
                Scale.minimum = min([Scale.minimum;O1.objs;O2.objs],[],1);
                Union = [P1,P2,O1,O2];
                % O1 contains conventional offspring first and direct CGAN offspring last.
                Variation1 = O1(1:numel(O1)-numel(Generated));
                [P1,F1] = GANCMO_IGDSelection([P1,O1,O2],Problem.N,true);
                [P2,F2] = GANCMO_IGDSelection([P2,Variation1,O2],Problem.N,false);
                [Archive,Scale,Guide] = GANCMO_IGDArchive.update(Archive,Union,W,Problem,Scale);
            end
        end
    end
end

function cleanup = streamScope(stream)
    previous = RandStream.getGlobalStream;
    RandStream.setGlobalStream(stream);
    cleanup = onCleanup(@()RandStream.setGlobalStream(previous));
end
