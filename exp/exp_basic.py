import os
import torch
import torch.nn as nn
from model import ModelPreTrain, ModelTTE, ModelPhase1, ModelPhase2, ModelTSE, ModelPSC, ModelPR
from torch import optim
from bitsandbytes.optim import Adam8bit

class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'PathFMPretrainOne': ModelPhase1.PathFMModel,
            'PathFMPretrainTwo': ModelPhase2.PathFMModel,
            'PathFMTTE': ModelTTE.PathFMTTE,
            'PathFMTSE': ModelTSE.PathFMTSE,
            'PathFMPSC': ModelPSC.PathFMPSC,
            'PathFMPR': ModelPR.PathFMTTE,
            'PathLLMTTE': ModelTTE.PathLLM,
            'PathLLMTSE': ModelTSE.PathLLM,
            'PathLLMPSC': ModelPSC.PathLLM,
            'LightPathTTE': ModelTTE.LightPath,
            'LightPathTSE': ModelTTE.LightPath,
            'LightPathPSC': ModelPSC.LightPath,
            'STARTTTE': ModelTTE.START,
            'STARTTSE': ModelTTE.START,
            'STARTPSC': ModelPSC.START,
            'HMTRLTTE': ModelTTE.HMTRL,
            'HMTRLTSE': ModelTTE.HMTRL,
            'HMTRLPSC': ModelPSC.HMTRL,
            'PathRankTTE': ModelTTE.PathRank,
            'PathRankTSE': ModelTTE.PathRank,
            'PathRankPSC': ModelPSC.PathRank,
            'TrembrTTE': ModelTTE.Trembr,
            'TrembrTSE': ModelTTE.Trembr,
            'TrembrPSC': ModelPSC.Trembr,
            'ToastTTE': ModelTTE.Toast,
            'ToastTSE': ModelTTE.Toast,
            'PIMTTE': ModelTTE.PIM,
            'PIMTSE': ModelTTE.PIM,
            'Node2vecTSE': ModelTTE.Node2vec,
            
        }
        self.model = self._build_model().cuda()
        self.model_optim = self._select_optimizer()
        self.criterion = self._select_criterion()
    def _build_model(self):
        raise NotImplementedError
        
    def _select_optimizer(self):

        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)#, weight_decay=1e-3)
        return model_optim
    
    def _select_criterion(self):
        raise NotImplementedError

    def _get_data(self):
        raise NotImplementedError

    def vali(self):
        raise NotImplementedError

    def train(self):
        raise NotImplementedError

    def test(self):
        raise NotImplementedError