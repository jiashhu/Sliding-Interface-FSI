from GenerateBasis import *
import numpy as np
from ngsolve import *
def GetBasisInfo(item,CoordsInt,CoordsExt,NodeIP_info):
    U_Proxy_Vals = []
    p_Proxy_Vals = []
    U_Proxy_grad_Vals = []
    #内部单元1 及与内部单元1相关联的三个单元的顶点坐标
    Int_El1_Co = CoordsInt[item[0],:]
    Ext_El1_11_Co = CoordsExt[item[1],:]
    Ext_El1_12_Co = CoordsExt[item[2],:]
    Ext_El1_21_Co = CoordsExt[item[3],:]

    #内部单元2 及与内部单元1相关联的三个单元的顶点坐标
    Int_El2_Co = CoordsInt[item[4],:]
    Ext_El2_12_Co = CoordsExt[item[5],:]
    Ext_El2_21_Co = CoordsExt[item[6],:]
    Ext_El2_22_Co = CoordsExt[item[7],:]
     
    p_El_list:List[Element] = []
    #与单元1相关的p空间
    p_El_list.append( Element(Int_El1_Co, order = 1, dim = 1) )
    p_El_list.append( Element(Ext_El1_11_Co, order = 1, dim = 1) )
    p_El_list.append( Element(Ext_El1_12_Co, order = 1, dim = 1) )
    p_El_list.append( Element(Ext_El1_21_Co, order = 1, dim = 1) )
    #与单元2相关的p空间
    p_El_list.append( Element(Int_El2_Co, order = 1, dim = 1) )
    p_El_list.append( Element(Ext_El2_12_Co, order = 1, dim = 1) )
    p_El_list.append( Element(Ext_El2_21_Co, order = 1, dim = 1) )
    p_El_list.append( Element(Ext_El2_22_Co, order = 1, dim = 1) )

    U_El_list:List[Element] = []
    #与单元1相关的U空间
    U_El_list.append( Element(Int_El1_Co, order = 2, dim = 3) )
    U_El_list.append( Element(Ext_El1_11_Co, order = 2, dim = 3) )
    U_El_list.append( Element(Ext_El1_12_Co, order = 2, dim = 3) )
    U_El_list.append( Element(Ext_El1_21_Co, order = 2, dim = 3) )
    #与单元2相关的U空间
    U_El_list.append( Element(Int_El2_Co, order = 2, dim = 3) )
    U_El_list.append( Element(Ext_El2_12_Co, order = 2, dim = 3) )
    U_El_list.append( Element(Ext_El2_21_Co, order = 2, dim = 3) )
    U_El_list.append( Element(Ext_El2_22_Co, order = 2, dim = 3) )

    for ii in range(8):
        #类中获得基函数信息
        p_El_list[ii].GetBasis()
        U_El_list[ii].GetBasis()
        
    #相交单元位置信息
    intersection_indice = [[0,1],[0,2],[0,3],[4,5],[4,6],[4,7]]
    #积分节点索引标记
    Integral_ind = 0
    #对所有相交单元对 进行迭代
    for intersection_tri in intersection_indice:
        #虽然物理意义上两个单元存在交集，但从求积节点角度发现可能没有公共求积节点，直接用[]填充
        if len(NodeIP_info[Integral_ind]) == 0:
            U_Proxy_Vals.append([])
            p_Proxy_Vals.append([])
            U_Proxy_grad_Vals.append([])
        else:
            #储存 p U 形函数
            p_ProxyList:List[SProxy] = []
            U_ProxyList:List[VProxy] = []
            #储存 p U 以及梯度U 在相应求积节点的结果
            U_Proxy_Val = []
            p_Proxy_Val = []
            U_Proxy_grad_Val = []

            for ii in intersection_tri:
                #得到相交两单元的形函数并储存至p_ProxyList  U_ProxyList
                p_ProxyList += p_El_list[ii].GetProxy()  #8个元素，每个单元有4个自由度, 共两个单元
                U_ProxyList += U_El_list[ii].GetProxy()  #60个元素, 每个单元有30个自由度, 共两个单元

            #对所有U形函数进行迭代
            for trial_U in U_ProxyList:
                #分别添加U的形函数以及梯度U形函数在积分节点的值
                U_Proxy_Val.append(np.array(trial_U.f.func(NodeIP_info[Integral_ind])))
                [[U1x,U2x,U3x],[U1y,U2y,U3y],[U1z,U2z,U3z]] = trial_U.grad()
                U_Proxy_grad_Val.append(
                    [   [[U1x.func(xx.reshape(1,-1))[0], U2x.func(xx.reshape(1,-1))[0], U3x.func(xx.reshape(1,-1))[0]],
                         [U1y.func(xx.reshape(1,-1))[0], U2y.func(xx.reshape(1,-1))[0], U3y.func(xx.reshape(1,-1))[0]],
                         [U1z.func(xx.reshape(1,-1))[0], U2z.func(xx.reshape(1,-1))[0], U3z.func(xx.reshape(1,-1))[0]]] for xx in NodeIP_info[Integral_ind]])
                
            for trial_p in p_ProxyList:
                p_Proxy_Val.append(np.array(trial_p.f.func(NodeIP_info[Integral_ind])))
            #将数据储存至最终变量，U_Proxy_Vals, p_Proxy_Vals, U_Proxy_grad_Vals里面分别有6个元素，每个元素为一对相交单元的信息
            U_Proxy_Vals.append(U_Proxy_Val)
            p_Proxy_Vals.append(p_Proxy_Val)
            U_Proxy_grad_Vals.append(U_Proxy_grad_Val)
        #更新求积节点信息
        Integral_ind += 1
    return U_Proxy_Vals,p_Proxy_Vals,U_Proxy_grad_Vals
def GenerateUVMat_single(p_Proxy_Vals, U_Proxy_Vals, W_IP_info, h):
    coe_jump = np.array(([[[1]]]*30+[[[-1]]]*30))
    coe_p_jump = np.array([[1]*4+[-1]*4]).reshape(-1,1)
    UV_value_list= []
    pq_value_list= []
    k = 100
    for ind in range(6):
        W_IP = np.array(W_IP_info[ind])
        U_Proxy_Val = U_Proxy_Vals[ind]
        p_Proxy_Val = p_Proxy_Vals[ind]
        if len(W_IP) > 0:
            # k/h*([u],[v])= 
            W_variant = W_IP.reshape(-1,1)
            U = np.array(U_Proxy_Val)
            U_jump = U*coe_jump
            W_U_jump = U_jump*W_variant
            New_U_jump = np.reshape(U_jump,(len(U_jump),-1))
            New_W_U_jump= np.reshape(W_U_jump,(len(W_U_jump),-1))
            
            Mat = np.dot(New_W_U_jump,New_U_jump.transpose())*k/h
            UV_value_list.append({
                'val': list(Mat.flatten('F'))
            })
            
            # k/h*([p],[q])=
            W_variant1 = W_IP.reshape(1,-1)
            p = np.array(p_Proxy_Val)
            newp = p.reshape(len(p),-1)
            p_jump = newp*coe_p_jump
            W_p_jump = p_jump*W_variant1
            Mat1 = np.dot(W_p_jump,p_jump.transpose())*k/h
            pq_value_list.append({
                'val': list(Mat1.flatten('F'))
            })
        else:
            UV_value_list.append({})
            pq_value_list.append({})
    return UV_value_list, pq_value_list
def GenerateUPMat(U_Proxy_Vals, p_Proxy_Vals, U_Proxy_grad_Vals, Vitem, pitem, num_Vdof, el_rank, theta0, NodeIP_info, W_IP_info, unvec, r, mu, UV_value_list, pq_value_list):
    '''
    U_Proxy_Vals, p_Proxy_Vals, U_Proxy_grad_Vals 为 U, p, grad(U)的形函数
    Vitem 速度函数空间信息
    pitem 压力函数空间信息
    num_Vdof 速度空间自由度总数，排序为先排U再排p, 此时p的自由度应该整体向后平移num_Vdof
    el_rank    参考单元el_rank = 0, 相较于参考单元，当前单元为参考单元逆时针的第el_rank个
    theta0  每个单元所占的弧长
    NodeIP_info 积分节点信息
    unvec 前一层数值结果离散值
    r 人工边界半径
    mu 方程参数
    h 空间网格步长
    '''
    U_Dofs_jump = np.array(([1]*30+[-1]*30))
    coe_jump = np.array(([[[1]]]*30+[[[-1]]]*30))
    coe_p = np.array(([[[1]]]*30+[[[0]]]*30))
    coe_n = np.array(([[[0]]]*30+[[[1]]]*30))
    RotPhi = el_rank*theta0
    RotMat = np.array([[np.cos(RotPhi), -np.sin(RotPhi), 0], [np.sin(RotPhi), np.cos(RotPhi), 0], [0,0,1]])
    #相交单元位置信息
    intersection_indice = [[0,1],[0,2],[0,3],[4,5],[4,6],[4,7]]
    Up_Mat_list, U_Mat_list, UV_Mat_list, pq_Mat_list= [],[],[],[]
    for ind in range(6):
        #积分节点原始信息
        IP_co = NodeIP_info[ind]
        # print(len(IP_co))
        if len(IP_co) > 0:
            #旋转后的求积节点
            IP_co_rotate = IP_co@RotMat.transpose()
            #权重信息
            W_IP = np.array(W_IP_info[ind])
            #将权重变换格式
            W_variant = W_IP.reshape(-1,1)
            #求积节点处的单位外法向量
            Nval = np.hstack([IP_co_rotate[:,:2],np.array([0]*len(IP_co_rotate)).reshape(-1,1)])/r
            # Nval_comput = np.array([[Nval[ii]] for ii in range(len(Nval))])
            Nval_comput = np.array([[Nval[ii],Nval[ii],Nval[ii]] for ii in range(len(Nval))])
            # print(Nval)
            # print(Nval_comput)
            # print(Nval_comput2)
            #生成对应相交单元对的p,U自由度列表
            U_Proxy_Val, p_Proxy_Val, U_Proxy_grad_Val = U_Proxy_Vals[ind], p_Proxy_Vals[ind], U_Proxy_grad_Vals[ind]
            # print(U_Proxy_grad_Val)
            pdofsList_old, UdofsList = [],[]
            for ii in intersection_indice[ind]:
                pdofsList_old += pitem[ii]
                #生成向量函数空间U的自由度列表
                UdofsList += Vitem[ii]
            '''
            注：排序为先排U再排p, 此时p的自由度应该整体向后平移
            '''
            #生成压力p的自由度列表
            pdofsList = list(map(lambda x: x+num_Vdof, pdofsList_old))

            # print(np.array(U_Proxy_Val))
            # print(np.array(p_Proxy_Val))
            # (p++p-,v+.n - v-.n) 
            U = np.array(U_Proxy_Val)
            p = np.array(p_Proxy_Val)
            U_jump = U*coe_jump
            U_jump_n = np.sum(U_jump*Nval,axis=2)
            p_new = np.reshape(p,(len(p),-1))*W_IP/2
            Up_Mat = np.dot(U_jump_n,p_new.transpose())
            
            "装配"
            col_ind = np.array([pdofsList for ii in range(len(UdofsList))])
            #进行转置
            row_ind = np.array([UdofsList for ii in range(len(pdofsList))]).transpose()
            Up_Mat_list.append({
                'col': list(col_ind.flatten('F')),
                'row': list(row_ind.flatten('F')),
                'val': list(Up_Mat.flatten('F'))
            })
            
            
            #若p为试探函数，v为检验函数，p的自由度节点分别为[3,4,5], v的自由度节点为[1,2]
            # Up_Mat = [1.3,1.4,1.5],[2.3,2.4,2.5]  Up_Mat.flatten('F') = 1.3,2.3,1.4,2.4,1.5,2.5
            # col_ind = [3,4,5],[3,4,5] col_ind.flatten('F') = 3,3,4,4,5,5
            # row_ind = [[1,2],[1,2],[1,2]].transpose() = [[1,1,1],[2,2,2]]
            # row_ind.flatten('F') = 1,2,1,2,1,2
            # 行列合并 = 1.3,2.3,1.4,2.4,1.5,2.5 = Up_Mat.flatten('F') 





            

            #装配UV矩阵
            # 1/2({(u.n)u}, [v]) - ({mu.D(u).n}, [v])
            
            "1/2({(u.n)u}, [v])"
            U_nNorm_p = sum([ np.sum(U_Proxy_Val[ind]*Nval,axis=1)*unvec[unii]
                    for ind,unii in enumerate(UdofsList) if U_Dofs_jump[ind] == 1])
            U_nNorm_n = sum([ np.sum(U_Proxy_Val[ind]*Nval,axis=1)*unvec[unii]
                    for ind,unii in enumerate(UdofsList) if U_Dofs_jump[ind] == -1])
            U_nNorm_p_new = np.reshape(U_nNorm_p,(len(U_nNorm_p),-1))
            U_nNorm_n_new = np.reshape(U_nNorm_n,(len(U_nNorm_n),-1))
            
            Un_U = (U*U_nNorm_p_new*coe_p + U*U_nNorm_n_new*coe_n)/4
            W_Un_U = Un_U*W_variant
            
            New_U_jump = np.reshape(U_jump,(len(U_jump),-1))
            New_W_Un_U = np.reshape(W_Un_U,(len(W_Un_U),-1))
            
            Mat1 = np.dot(New_W_Un_U,New_U_jump.transpose())

            
            "- ({mu.D(u).n}, [v])"
            U_Grad = np.array(U_Proxy_grad_Val)
            U_Grad_T = U_Grad.swapaxes(2, 3)
            U_Grad_TR = np.dot(U_Grad_T,RotMat.transpose())
            U_Grad_all = U_Grad_TR+U_Grad_TR.swapaxes(2, 3)
            inner_U_Grad_all_N = U_Grad_all*Nval_comput
            U_Grad_N = np.sum(inner_U_Grad_all_N,3)
            New_U_Grad_N = np.reshape(U_Grad_N,(len(U_Grad_N),-1))
            
            W_U_jump = U_jump*W_variant
            New_W_U_jump = np.reshape(W_U_jump,(len(W_U_jump),-1))
            
            Mat2 = np.dot(New_U_Grad_N,New_W_U_jump.transpose())*(-mu/2)
            
            "1/2({(u.n)u}, [v]) - ({mu.D(u).n}, [v])"
            Mat = Mat1 + Mat2
            
            "装配"
            col_ind = np.array([UdofsList for ii in range(len(UdofsList))])
            row_ind = col_ind.transpose()
            U_Mat_list.append({
                'col': list(col_ind.flatten('F')),
                'row': list(row_ind.flatten('F')),
                'val': list(Mat.flatten('F'))
            })
            
            # k/h*([u],[v])= 
            value = UV_value_list[ind]
            "装配"
            UV_assemble_inf = {
                'col': list(col_ind.flatten('F')),
                'row': list(row_ind.flatten('F'))}
            UV_assemble_inf.update(value)
            UV_Mat_list.append(UV_assemble_inf)
            
            # k/h*([p],[q])= 
            value = pq_value_list[ind]
            col_ind = np.array([pdofsList for ii in range(len(pdofsList))])
            row_ind = col_ind.transpose()
            "装配"
            pq_assemble_inf = {
                'col': list(col_ind.flatten('F')),
                'row': list(row_ind.flatten('F'))}
            pq_assemble_inf.update(value)
            pq_Mat_list.append(pq_assemble_inf)
            
    #将每种矩阵装配信息放置于单独字典中
    U_mat  = {key: list(np.array([U_Mat_list[ii].get(key, 0) for ii in range(len(U_Mat_list))]).flatten())
                    for key in ['col','row','val']}
    Up_mat = {key: list(np.array([Up_Mat_list[ii].get(key, 0) for ii in range(len(Up_Mat_list))]).flatten())
                    for key in ['col','row','val']}
    UV_mat  = {key: list(np.array([UV_Mat_list[ii].get(key, 0) for ii in range(len(UV_Mat_list))]).flatten())
                    for key in ['col','row','val']}
    pq_mat  = {key: list(np.array([pq_Mat_list[ii].get(key, 0) for ii in range(len(pq_Mat_list))]).flatten())
                    for key in ['col','row','val']}
    return [U_mat, Up_mat, UV_mat, pq_mat]
class NGMO():
    def myCOO(row:list,col:list,val:list,m,n,tag):
        '''
            tag可选参数为 'scipy.sparse' or 'ngsolve.la.Spar...', row, col, val均为list
        '''
        # if tag == 'scipy':
        #     return coo_matrix((val,(row,col)),(m,n))
        if tag == 'ngsolve':
            return la.SparseMatrixd.CreateFromCOO(row,col,val,m,n)