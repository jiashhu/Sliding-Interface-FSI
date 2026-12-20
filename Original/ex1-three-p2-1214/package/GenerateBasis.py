import numpy as np
from typing import List
from numpy import ndarray
class CompObj:
    #标量函数类
    def __init__(self, func) -> None:
        self.func = func

class VCompObj:
    '''
        需要写一个向量基函数的取值方法（向量CompObj的计算方法）
        使得输入k个点，向量基函数可以输出k个点上每个点的向量值。每行对应一个点的函数值
    '''
    def __init__(self, COList:List[CompObj]) -> None:
        self.comp = COList
        
    def func(self,G_X):
        '''
            输出函数在 G_X 上的值
        '''
        # self.comp 为 List[ComObj] 三维情况下包含三个元素 [ComObj0, ComObj1, ComObj2]
        # 对于G_X = np.array([[x0,y0,z0], [x1,y1,z1], [x2,y2,z2], ....])
        # np.array([comp_obj.func(G_X) for comp_obj in self.comp]) = 
        # [[ComObj0.fun(P0), ComObj0.fun(P1), ComObj0.fun(P2), ...], 
        #  [ComObj1.fun(P0), ComObj1.fun(P1), ComObj1.fun(P2), ...],
        #  [ComObj2.fun(P0), ComObj2.fun(P1), ComObj2.fun(P2), ...]]
        #再进行转置
        # [[ComObj0.fun(P0), ComObj1.fun(P0), ComObj2.fun(P0)], 
        #  [ComObj0.fun(P1), ComObj1.fun(P1), ComObj2.fun(P1)],
        #  [ComObj0.fun(P2), ComObj1.fun(P2), ComObj2.fun(P2)]，
        #   .................................................]
        # 即每一行对应一个点的向量值结果
        return np.transpose(np.array([comp_obj.func(G_X) for comp_obj in self.comp]))
    
class SProxy:
    def __init__(self, f:CompObj, diffx:CompObj, diffy:CompObj, diffz:CompObj) -> None:
        self.f = f
        self.Diffx = diffx
        self.Diffy = diffy
        self.Diffz = diffz
class VProxy:
    '''
        基函数类，标量基函数也看成是一维的向量基函数类。
    '''
    def __init__(self, vcomp: List[SProxy]) -> None:
        self.f = VCompObj([comp.f for comp in vcomp])
        self.Diffx = VCompObj([comp.Diffx for comp in vcomp])
        self.Diffy = VCompObj([comp.Diffy for comp in vcomp])
        self.Diffz = VCompObj([comp.Diffz for comp in vcomp])
    # 以All_Proxy[0] = VProxy = List[SProxy] = [SProxy(U_P0), SProxy(0), SProxy(0)]
    # All_Proxy[0].Diffx = VCompObj([SProxy(U_P0).Diffx, SProxy(0).Diffx, SProxy(0).Diffx])
    # All_Proxy[0].Diffx.comp = [SProxy(U_P0).Diffx, SProxy(0).Diffx, SProxy(0).Diffx]

    # 相应地
    # All_Proxy[0].Diffy.comp = [SProxy(U_P0).Diffy, SProxy(0).Diffy, SProxy(0).Diffy]
    # All_Proxy[0].Diffz.comp = [SProxy(U_P0).Diffz, SProxy(0).Diffz, SProxy(0).Diffz]
    # res为3*3的矩阵, 每个矩阵元素都为CompObj对象
    # grad
    # 第一行即为向量值函数(本质为三个函数)的x方向导数
    # 第二行即为向量值函数(本质为三个函数)的y方向导数
    # 第三行即为向量值函数(本质为三个函数)的z方向导数
    def grad(self):
        # nabla U
        res = []
        res.append(self.Diffx.comp)
        res.append(self.Diffy.comp)
        res.append(self.Diffz.comp)
        res:ndarray[CompObj] = np.array(res,dtype = CompObj)
        return res
    
def nil(Coords):
    # zero function
    return np.zeros(len(Coords))
Nil = CompObj(nil)
#零函数, 用于补齐无关当前自由度的基函数信息
Nil_Proxy = SProxy(Nil,Nil,Nil,Nil)

class MyVertice():
    '''
        properties, f, Diffx, Diffy, Diffz, they are CompObj
    '''
    def __init__(self):
        # define Vertice by its element number, Coords, dof
        self.coefs = []
        
    def GetBasis(self,Coords):
        # np.linalg.inv()矩阵求逆
        # 此处得到的向量刚好为ax+by+cz+d 所对应的[a,b,c,d]
        self.coefs = np.linalg.inv(Coords)@np.array([1,0,0,0])

        def Eval(Coords):
            res = self.coefs[0]*Coords[:,0] + self.coefs[1]*Coords[:,1] + self.coefs[2]*Coords[:,2] + self.coefs[3]
            return res
        def Evaldx(Coords):
            a, b, c, d = self.coefs
            return a*np.ones(len(Coords))
        def Evaldy(Coords):
            a, b, c, d = self.coefs
            return b*np.ones(len(Coords))
        def Evaldz(Coords):
            a, b, c, d = self.coefs
            return c*np.ones(len(Coords))
        self.SProxy = SProxy(CompObj(Eval), CompObj(Evaldx), CompObj(Evaldy), CompObj(Evaldz))
class MyEdge():
    def __init__(self):
        self.edge_v = []

    def GetBasis(self,coe_i,coe_j):
        # coe_i,coe_j为vi,vj顶点基函数的系数
        self.edge_v.append(coe_i)
        self.edge_v.append(coe_j)
        def Eval(Coords):
            # 此处为构造边中点的基函数
            # a0*x + b0*y + c0*z + d0在x0,y0处取为1在其他顶点取为0
            # a1*x + b1*y + c1*z + d1在x1,y1处取为1在其他顶点取为0
            #  因为NGsolve中使用的不是拉格朗日元，其边上的基函数为
            # -1/2*(a0*x + b0*y + c0*z + d0)*(a1*x + b1*y + c1*z + d1)
            res = np.zeros(len(Coords))
            a0, b0, c0, d0 = self.edge_v[0].coefs
            a1, b1, c1, d1 = self.edge_v[1].coefs
            res = -1/2*(a0*Coords[:,0] + b0*Coords[:,1] + c0*Coords[:,2] + d0)*(a1*Coords[:,0] + b1*Coords[:,1] + c1*Coords[:,2] + d1)
            return res
        def Evaldx(Coords):
            # -1/2*(a0*(a1*x + b1*y + c1*z + d1) + a1*(a0*x + b0*y + c0*z + d0))
            res = np.zeros(len(Coords))
            a0, b0, c0, d0 = self.edge_v[0].coefs
            a1, b1, c1, d1 = self.edge_v[1].coefs
            res0 = a0*Coords[:,0] + b0*Coords[:,1] + c0*Coords[:,2] + d0
            res1 = a1*Coords[:,0] + b1*Coords[:,1] + c1*Coords[:,2] + d1
            res = -1/2 * (a0 * res1 + a1 * res0)
            return res
        def Evaldy(Coords):
            # -1/2*(b0*(a1*x + b1*y + c1*z + d1) + b1*(a0*x + b0*y + c0*z + d0))
            res = np.zeros(len(Coords))
            a0, b0, c0, d0 = self.edge_v[0].coefs
            a1, b1, c1, d1 = self.edge_v[1].coefs
            res0 = a0*Coords[:,0] + b0*Coords[:,1] + c0*Coords[:,2] + d0
            res1 = a1*Coords[:,0] + b1*Coords[:,1] + c1*Coords[:,2] + d1
            res = -1/2 * (b0 * res1 + b1 * res0)
            return res
        def Evaldz(Coords):
            # -1/2*(c0*(a1*x + b1*y + c1*z + d1) + c1*(a0*x + b0*y + c0*z + d0))
            res = np.zeros(len(Coords))
            a0, b0, c0, d0 = self.edge_v[0].coefs
            a1, b1, c1, d1 = self.edge_v[1].coefs
            res0 = a0*Coords[:,0] + b0*Coords[:,1] + c0*Coords[:,2] + d0
            res1 = a1*Coords[:,0] + b1*Coords[:,1] + c1*Coords[:,2] + d1
            res = -1/2 * (c0 * res1 + c1 * res0)
            return res

        self.SProxy = SProxy(CompObj(Eval), CompObj(Evaldx), CompObj(Evaldy), CompObj(Evaldz))

def GetDimProxy(ii,dim,scalarproxy:SProxy):
    # vectorial proxy function with ii component as the scalar basis function
    funcList = []
    for jj in range(dim):
        if jj == ii:
            funcList.append(scalarproxy)
        else:
            funcList.append(Nil_Proxy)
    return VProxy(funcList)

class Element():
    def __init__(self, Coords, order, dim):
        self.Coords = Coords
        self.order = order
        self.dim = dim
        self.v_basis:List[MyVertice] = []
        self.e_basis:List[MyEdge] = []
        self.edge_vn = [
            [3,0],[3,1],[3,2],[0,1],[0,2],[1,2]
        ]
        #按照单元边界自由度的排序分配每个边界的两个顶点
    def GetBasis(self):
        for ii in range(4):
            vbasis = MyVertice()
            ind = [0,1,2,3]
            ind.remove(ii)  #将ii节点从当前位置移除
            ind.insert(0,ii) #将ii节点移动至首位，这个得到的逆矩阵第一列的元素即为ii节点对应基函数的系数
            Coords = np.hstack([self.Coords[ind,:],[[1],[1],[1],[1]]])
            vbasis.GetBasis(Coords)
            self.v_basis.append(vbasis)
        for ii in range(6):
            ebasis = MyEdge()
            #按照顺序给出楞中点相应的两个端点处基函数的系数, 得到中点基函数的表达式
            ebasis.GetBasis(*[self.v_basis[jj] for jj in self.edge_vn[ii]])
            self.e_basis.append(ebasis)
    def GetProxy(self):
        Scal_Proxy:List[SProxy] = []
        if self.order == 1:
            Scal_Proxy += [ii.SProxy for ii in self.v_basis]
        elif self.order == 2:
            Scal_Proxy += [ii.SProxy for ii in self.v_basis + self.e_basis]
        All_Proxy:List[VProxy] = []
        for ii in range(self.dim):
            for SP in Scal_Proxy:
                All_Proxy.append(GetDimProxy(ii,self.dim,SP))
                #所有基函数写成 All_Proxy = List(VProxy) 共有 (4+6)*3个VProxy
                #设顶点P0,P1,P2,P3中点M0,M1,M2,M3,M4,M5
                # All_Proxy 分为0-3-9 10-13-19 20-23-29 三部分
                # All_Proxy[0] =  [SProxy(U_P0), SProxy(0), SProxy(0)] --- All_Proxy[3] =  [SProxy(U_P3), SProxy(0), SProxy(0)]
                # All_Proxy[4] =  [SProxy(U_M0), SProxy(0), SProxy(0)] --- All_Proxy[9] =  [SProxy(U_M5), SProxy(0), SProxy(0)]
                # All_Proxy[10] = [SProxy(0), SProxy(U_P0), SProxy(0)] --- All_Proxy[13] = [SProxy(0), SProxy(U_P3), SProxy(0)]
                # All_Proxy[14] = [SProxy(0), SProxy(U_M0), SProxy(0)] --- All_Proxy[19] = [SProxy(0), SProxy(U_M5), SProxy(0)]
                # All_Proxy[20] = [SProxy(0), SProxy(0), SProxy(U_P0)] --- All_Proxy[23] = [SProxy(0), SProxy(0), SProxy(U_P3)]
                # All_Proxy[24] = [SProxy(0), SProxy(0), SProxy(U_M0)] --- All_Proxy[29] = [SProxy(0), SProxy(0), SProxy(U_M5)]
        return All_Proxy