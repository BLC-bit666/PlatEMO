classdef IMTCMO_IGD < ALGORITHM
% <2024> <multi> <real/integer/label/binary/permutation> <constrained>
% type --- 1 --- Type of operator (1. GA 2. DE)
% Improved evolutionary multitasking-based CMOEA

%------------------------------- Reference --------------------------------
% K. Qiao, J. Liang, K. Yu, C. Yue, H. Lin, D. Zhang, and B. Qu.
% Evolutionary constrained multiobjective optimization: scalable
% high-dimensional constraint benchmarks and algorithm. IEEE Transactions
% on Evolutionary Computation, 2024, 28(4): 965-979.
%------------------------------- Copyright --------------------------------
% Copyright (c) 2026 BIMK Group. You are free to use the PlatEMO for
% research purposes. All publications which use this platform or any code
% in the platform should acknowledge the use of "PlatEMO" and reference "Ye
% Tian, Ran Cheng, Xingyi Zhang, and Yaochu Jin, PlatEMO: A MATLAB platform
% for evolutionary multi-objective optimization [educational forum], IEEE
% Computational Intelligence Magazine, 2017, 12(4): 73-87".
%--------------------------------------------------------------------------

% This function is written by Kangjia Qiao (email: qiaokangjia@yeah.net)

    methods
        function main(Algorithm,Problem)
            recordStep = 50*double(Problem.N);
            type = Algorithm.ParameterSet(1);
            assert(isnumeric(type) && isscalar(type) && isreal(type) && ismember(type,[1 2]), ...
                'IMTCMO:BadOperatorType','type must be 1 (GA) or 2 (DE).');
            utility = fullfile(fileparts(which('ALGORITHM')),'Utility functions');
            addpath(utility,'-begin');
            for name = {'TournamentSelection','OperatorGA','OperatorGAhalf','OperatorDE'}
                assert(strcmp(which(name{1}),fullfile(utility,[name{1},'.m'])), ...
                    'IMTCMO:ShadowedOperator','Expected the native Utility functions implementation of %s.',name{1});
            end
            %% Generate random population
            Population1 = Problem.Initialization();
            Fitness1    = IMTCMO_IGDCalFitness(Population1.objs,Population1.cons);
            Zmin1       = min(Population1.objs,[],1);

            Population2 = Problem.Initialization();
            Fitness2    = IMTCMO_IGDCalFitness(Population2.objs,Population2.cons);
            Zmin2       = min(Population2.objs,[],1);

            cons = [Population1.cons;Population2.cons];
            cons(cons<0) = 0;
            VAR0 = max(sum(cons,2));
            if VAR0 == 0
                VAR0 = 1;
            end
            X=0;
            
            %% Optimization
            generation = 0;
            nextRecordFE = recordStep;
            Algorithm.metric.IGD_history = zeros(0,3);
            while true
                while Problem.FE >= nextRecordFE
                    Algorithm.metric.IGD_history(end+1,:) = [generation,Problem.FE,Problem.CalMetric('IGD',Population1)];
                    nextRecordFE = nextRecordFE + recordStep;
                end
                if ~Algorithm.NotTerminated(Population1); break; end
                generation = generation + 1;
                %% Udate the epsilon value
                cp  = (-log(VAR0)-6)/log(1-0.5);
                VAR = VAR0*(1-X)^cp;

                %% Offspring generation
                MatingPool = [Population1(randsample(Problem.N,Problem.N))];
                [Mate1,Mate2,Mate3]  = IMTCMO_IGDNeighbor_Pairing_Strategy(MatingPool,Zmin1);
                if type==1
                    Offspring1 = OperatorGAhalf(Problem,[Mate1,Mate2]);
                else
                    Offspring1(1:Problem.N/2) = IMTCMO_IGDOperatorDE_rand_1(Problem,Mate1(1:Problem.N/2), Mate2(1:Problem.N/2), Mate3(1:Problem.N/2));
                    Offspring1(1+Problem.N/2:Problem.N) = IMTCMO_IGDOperatorDE_pbest_1_main(Population1, Problem.N/2, Problem, Fitness1, 0.1);
                end

                MatingPool = [Population2(randsample(Problem.N,Problem.N))];
                [Mate1,Mate2,Mate3]  = IMTCMO_IGDNeighbor_Pairing_Strategy(MatingPool,Zmin2);
                if type==1
                    Offspring2 = OperatorGAhalf(Problem,[Mate1,Mate2]);
                else
                    Offspring2(1:Problem.N/2) = IMTCMO_IGDOperatorDE_rand_1(Problem,Mate1(1:Problem.N/2),Mate2(1:Problem.N/2),Mate3(1:Problem.N/2));
                    Offspring2(1+Problem.N/2:Problem.N) = IMTCMO_IGDOperatorDE_pbest_1_main(Population2, Problem.N/2, Problem, Fitness2, 0.1);
                end

                Zmin1 = min([Zmin1;Offspring1.objs],[],1);
                Zmin2 = min([Zmin2;Offspring2.objs],[],1);

                %% Environmental selection
                [Population1,Fitness1] = IMTCMO_IGDMain_task_EnvironmentalSelection([Population1,Offspring1,Offspring2], Problem.N, true);
                [Population2,Fitness2] = IMTCMO_IGDAuxiliray_task_EnvironmentalSelection([Population2,Offspring2,Offspring1], Problem.N, VAR);

                X=X+1/(Problem.maxFE/Problem.N);
            end
        end
    end
end